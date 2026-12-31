from __future__ import annotations

import unittest
from datetime import datetime, timezone
from unittest.mock import patch,MagicMock
from urllib.error import HTTPError

from agentweather.config import Settings
from agentweather.ingestion import collect_current_record,_get_json,IngestionError


SETTINGS = Settings(
    city_name="Lahore",
    latitude=31.5204,
    longitude=74.3587,
    timezone="Asia/Karachi",
    aqicn_station_id="A541198",
    openweather_api_key="test-openweather",
    aqicn_api_token="test-aqicn",
)


OPENWEATHER_RESPONSE = {
    "dt": 1766394000,
    "main": {"temp": 21.4, "humidity": 51},
    "wind": {"speed": 2.6, "deg": 310},
    "rain": {"1h": 0.2},
    "weather": [{"description": "light rain"}],
}


AQICN_RESPONSE = {
    "status": "ok",
    "data": {
        "aqi": 168,
        "time": {"iso": "2025-12-22 14:00:00"},
        "iaqi": {
            "pm25": {"v": 168},
            "pm10": {"v": 92},
            "o3": {"v": 12.4},
        },
        "city": {"name": "Lahore"},
    },
}


class IngestionTests(unittest.TestCase):
    @patch('agentweather.ingestion.time.sleep')
    @patch('agentweather.ingestion.urlopen')
    def test_transient_timeout_retries_and_returns_actual_payload(self,open_url,sleep):
        response=MagicMock()
        response.__enter__.return_value.read.return_value=b'{"hourly":{"time":[]}}'
        open_url.side_effect=[TimeoutError('read timed out'),response]
        self.assertEqual(_get_json('https://example.test',{}),{'hourly':{'time':[]}})
        self.assertEqual(open_url.call_count,2)
        sleep.assert_called_once_with(2)

    @patch('agentweather.ingestion.time.sleep')
    @patch('agentweather.ingestion.urlopen')
    def test_invalid_credentials_are_not_retried(self,open_url,sleep):
        open_url.side_effect=HTTPError('https://example.test',403,'Forbidden',{},None)
        with self.assertRaisesRegex(IngestionError,'HTTP 403'):
            _get_json('https://example.test',{})
        self.assertEqual(open_url.call_count,1)
        sleep.assert_not_called()

    @patch('agentweather.ingestion.time.sleep')
    @patch('agentweather.ingestion.urlopen')
    def test_transient_failures_stop_after_three_requests(self,open_url,sleep):
        open_url.side_effect=TimeoutError('read timed out')
        with self.assertRaisesRegex(IngestionError,'TimeoutError'):
            _get_json('https://example.test',{})
        self.assertEqual(open_url.call_count,3)
        self.assertEqual(sleep.call_count,2)

    @patch("agentweather.ingestion._get_json")
    def test_combines_sources_into_one_hourly_record(self, get_json):
        get_json.side_effect = [OPENWEATHER_RESPONSE, AQICN_RESPONSE]
        collected_at = datetime(2025, 12, 22, 9, 37, 12, tzinfo=timezone.utc)

        record = collect_current_record(SETTINGS, collected_at=collected_at)

        self.assertEqual(record["city"], "Lahore")
        self.assertEqual(record["ingestion_hour_utc"], "2025-12-22T09:00:00+00:00")
        self.assertEqual(record["weather"]["temperature_c"], 21.4)
        self.assertEqual(record["weather"]["precipitation_mm_1h"], 0.2)
        self.assertEqual(record["air_quality"]["aqi"], 168.0)
        self.assertEqual(record["air_quality"]["pm25"], 168.0)
        self.assertIsNone(record["air_quality"]["no2"])
        self.assertEqual(get_json.call_count, 2)


if __name__ == "__main__":
    unittest.main()

