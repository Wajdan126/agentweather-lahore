import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from agentweather.hopsworks_store import disable_hudi_metadata_index


def fixture_writer():
    name='lahore_agent_calls_2_offline_fg_materialization'
    prefix=f'hdfs:///Projects/test_project/Resources/jobs/{name}/'
    original={'name':'lahore_agent_calls','version':'2','feature_store':'test_featurestore',
              'write_options':{'wait_for_job':'false'}}
    resources={prefix+'config_original':json.dumps(original)}
    uploads=[]
    saves=[]
    class Dataset:
        def path_exists(self,path):
            return 'hdfs:///Projects/test_project/'+path in resources
        def download(self,remote,local_path,overwrite=False):
            path=Path(local_path)/remote.rsplit('/',1)[1]
            path.write_text(resources[remote],encoding='utf-8')
            return str(path)
        def upload(self,path,upload_path,overwrite):
            assert upload_path==f'Resources/jobs/{name}'
            assert overwrite is False
            resources[prefix+Path(path).name]=Path(path).read_text(encoding='utf-8')
            uploads.append(path)
    job=SimpleNamespace(name=name,config={'defaultArgs':f'-op offline_fg_materialization -path {prefix}config_original'})
    def save():
        saves.append(job.config.copy())
        return job
    job.save=save
    group=SimpleNamespace(id=123,name='lahore_agent_calls',version=2,materialization_job=job)
    project=SimpleNamespace(get_dataset_api=lambda:Dataset())
    return project,group,resources,original,uploads,saves


def test_existing_writer_uses_new_config_and_keeps_original_intact():
    project,group,resources,original,uploads,saves=fixture_writer()
    assert disable_hudi_metadata_index(project,group,'test_project')
    old_path=next(path for path in resources if path.endswith('config_original'))
    assert json.loads(resources[old_path])==original
    new_path=group.materialization_job.config['defaultArgs'].split('-path ')[1]
    updated=json.loads(resources[new_path])
    assert updated['write_options']=={'wait_for_job':'false','hoodie.metadata.enable':'false'}
    assert updated['name']==original['name']
    assert len(uploads)==1 and not saves
    assert not disable_hudi_metadata_index(project,group,'test_project')
    assert len(uploads)==1 and not saves
    group.materialization_job.config['defaultArgs']=f'-op offline_fg_materialization -path {old_path}'
    assert disable_hudi_metadata_index(project,group,'test_project')
    assert len(uploads)==1 and not saves


def test_writer_configuration_cannot_escape_project_and_job_scope():
    project,group,resources,original,uploads,saves=fixture_writer()
    with pytest.raises(ValueError,match='outside this project/job'):
        disable_hudi_metadata_index(project,group,'different_project')
    assert not uploads and not saves


def test_writer_configuration_must_match_feature_group():
    project,group,resources,original,uploads,saves=fixture_writer()
    group.version=99
    with pytest.raises(ValueError,match='does not match'):
        disable_hudi_metadata_index(project,group,'test_project')
    assert not uploads and not saves
