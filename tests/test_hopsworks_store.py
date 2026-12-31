from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentweather.hopsworks_store import (
    HopsworksConfig,
    fetch_training_features_from_hopsworks,
    prepare_feature_groups,
    upload_to_hopsworks,
)


class FakeFeatureGroup:
    def __init__(self):
        self.inserted = []

    def insert(self, frame, operation, wait=False, write_options=None):
        self.inserted.append((frame.copy(), operation))
        self.write_options = write_options


class FakeFeatureStore:
    def __init__(self):
        self.calls = []
        self.groups = []

    def get_or_create_feature_group(self, **kwargs):
        self.calls.append(kwargs)
        group = FakeFeatureGroup()
        self.groups.append(group)
        return group


class FakeReadQuery:
    def __init__(self, frame):
        self.frame = frame

    def read(self):
        return self.frame.copy()


class FakeReadableFeatureGroup:
    def __init__(self, frame):
        self.frame = frame

    def select_all(self):
        return FakeReadQuery(self.frame)


class FakeProject:
    def __init__(self):
        self.feature_store = FakeFeatureStore()

    def get_feature_store(self):
        return self.feature_store


class FakeHopsworks:
    def __init__(self):
        self.project = FakeProject()
        self.login_kwargs = None

    def login(self, **kwargs):
        self.login_kwargs = kwargs
        return self.project


class HopsworksStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        (root / "raw").mkdir()
        (root / "processed").mkdir()
        timestamps = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
        raw = pd.DataFrame(
            {
                "timestamp_utc": timestamps,
                "aqi": [100.0, 101.0, 102.0],
                "temperature_c": [20.0, 21.0, 22.0],
            }
        )
        featured = raw.assign(
            aqi_lag_1h=[99.0, 100.0, 101.0],
            target_aqi_t_plus_24h=[120.0, 121.0, 122.0],
        )
        raw.to_csv(root / "raw" / "lahore_hourly_test.csv", index=False)
        featured.to_csv(root / "processed" / "lahore_features_test.csv", index=False)
        featured.to_csv(root / "processed" / "training.csv", index=False)
        self.root = root

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_prepares_three_groups_and_keeps_labels_offline(self):
        uploads = prepare_feature_groups(self.root)

        self.assertEqual([upload.name for upload in uploads], [
            "lahore_observations",
            "lahore_engineered_features",
            "lahore_training_features",
        ])
        self.assertNotIn("target_aqi_t_plus_24h", uploads[1].frame.columns)
        self.assertIn("target_aqi_t_plus_24h", uploads[2].frame.columns)
        self.assertFalse(uploads[2].online_enabled)
        self.assertTrue(all(upload.version==2 for upload in uploads))
        self.assertTrue(all(not upload.online_enabled for upload in uploads))

    def test_upload_uses_python_engine_and_upserts(self):
        fake = FakeHopsworks()
        config = HopsworksConfig(project="agentweather", api_key="secret")

        summary = upload_to_hopsworks(config, self.root, hopsworks_module=fake)

        self.assertEqual(fake.login_kwargs["engine"], "python")
        self.assertEqual(fake.login_kwargs["project"], "agentweather")
        self.assertEqual(len(fake.project.feature_store.calls), 3)
        self.assertTrue(all(group.inserted[0][1] == "upsert" for group in fake.project.feature_store.groups))
        self.assertTrue(all(group.write_options=={'hoodie.metadata.enable':'false'} for group in fake.project.feature_store.groups))
        self.assertEqual(summary.groups["lahore_observations"], 3)

    def test_training_reads_from_feature_store(self):
        frame = pd.DataFrame(
            {
                "city": ["Lahore", "Lahore"],
                "timestamp_utc": pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC"),
                "temperature_c": [20.0, 21.0],
                "target_temperature_c_t_plus_24h": [21.0, 22.0],
            }
        )

        class ReadStore:
            def get_feature_group(self, name, version):
                self.name = name
                self.version = version
                return FakeReadableFeatureGroup(frame)

        class ReadProject:
            def get_feature_store(self):
                return ReadStore()

        class ReadHopsworks:
            @staticmethod
            def login(**kwargs):
                return ReadProject()

        output = Path(self.temp_dir.name) / "training_from_feature_store.csv"
        path = fetch_training_features_from_hopsworks(
            HopsworksConfig(project="agentweather", api_key="secret"),
            output,
            hopsworks_module=ReadHopsworks,
        )
        loaded = pd.read_csv(path)
        self.assertNotIn("city", loaded.columns)
        self.assertIn("target_temperature_c_t_plus_24h", loaded.columns)
        self.assertEqual(len(loaded), 2)

    def test_recovery_worker_only_upserts_requested_group(self):
        fake=FakeHopsworks()
        summary=upload_to_hopsworks(HopsworksConfig('agentweather','secret'),self.root,
            hopsworks_module=fake,only_group='lahore_engineered_features')
        self.assertEqual(summary.groups,{'lahore_engineered_features':3})
        self.assertEqual(len(fake.project.feature_store.calls),1)
        self.assertEqual(fake.project.feature_store.calls[0]['name'],'lahore_engineered_features')

    def test_raw_source_migration_preserves_payload_and_disables_broken_metadata_index(self):
        import json
        path=self.root/'processed/dashboard_snapshot/live_history.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps([{'source':'aqicn','timestamp_utc':'2026-01-01T00:00:00Z',
            'collected_at_utc':'2026-01-01T00:10:00Z','payload':{'aqi':321}}]))
        fake=FakeHopsworks()
        upload_to_hopsworks(HopsworksConfig('agentweather','secret'),self.root,
            hopsworks_module=fake,only_group='lahore_live_api_records')
        self.assertEqual(fake.project.feature_store.calls[0]['version'],2)
        group=fake.project.feature_store.groups[0]
        self.assertEqual(group.write_options,{'hoodie.metadata.enable':'false'})
        self.assertEqual(json.loads(group.inserted[0][0].payload.iloc[0]),{'aqi':321})

    def test_restore_source_history_uses_legacy_only_during_migration(self):
        from scripts.restore_source_history import restore_records
        frame=pd.DataFrame([{'source':'aqicn','timestamp_utc':pd.Timestamp('2026-01-01',tz='UTC'),
            'collected_at_utc':'2026-01-01T00:10:00Z','payload':'{"aqi":321}'}])
        class Store:
            def __init__(self): self.versions=[]
            def get_feature_group(self,name,version):
                self.versions.append(version)
                if version==2: raise RuntimeError('Feature group not found')
                return FakeReadableFeatureGroup(frame)
        store=Store()
        self.assertEqual(restore_records(store)[0]['payload'],{'aqi':321})
        self.assertEqual(store.versions,[2,1])

    def test_source_readback_detects_changed_payload_even_when_timestamp_matches(self):
        from scripts.verify_feature_store import verify_source_records
        expected=[{'source':'aqicn','timestamp_utc':'2026-01-01T00:00:00Z',
            'collected_at_utc':'2026-01-01T00:10:00Z','payload':{'aqi':321}}]
        raw=pd.DataFrame([dict(expected[0],timestamp_utc=pd.Timestamp(expected[0]['timestamp_utc']),payload='{"aqi":321}')])
        self.assertEqual(verify_source_records(raw,expected),1)
        raw.loc[0,'payload']='{"aqi":123}'
        with self.assertRaisesRegex(AssertionError,'payload differs'):
            verify_source_records(raw,expected)


if __name__ == "__main__":
    unittest.main()

