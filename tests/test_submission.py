from pathlib import Path
import hashlib
import json
import os
import pytest
from nccf.reproduce import validate_metadata, require_compute, init, verify_run

def test_frozen_paper_cohort_and_physical_sources():
    assert validate_metadata()['rows']==20250

def test_no_compute_without_scheduler(monkeypatch):
    for name in ['LSB_JOBID','SLURM_JOB_ID','PBS_JOBID']:monkeypatch.delenv(name,raising=False)
    with pytest.raises(RuntimeError,match='allocation'):require_compute()

def test_run_preserves_inputs_and_rejects_overwrite_or_tampering(tmp_path):
    root=tmp_path/'new';init(root);verify_run(root)
    with pytest.raises(FileExistsError):init(root)
    with (root/'manifest.json').open('a') as f:f.write(' ')
    with pytest.raises(ValueError,match='input changed'):verify_run(root)

def test_original_index_map_matches_subset_length():
    base=Path(__file__).resolve().parents[1]/'data'
    ids=json.loads((base/'original_indices.json').read_text())
    assert len(ids)==20250 and ids==sorted(set(ids))


def test_checkpoint_binding_rejects_changed_graph_before_loading(tmp_path):
    from nccf.io import write, sha, verify_checkpoint
    graph=tmp_path/'stage_0.pt';graph.write_bytes(b'test graph')
    write(tmp_path/'cost.json',[dict(stage=0,checkpoint_sha256=sha(graph))])
    verify_checkpoint(tmp_path,0,graph)
    graph.write_bytes(b'changed graph')
    with pytest.raises(ValueError,match='training-time binding'):verify_checkpoint(tmp_path,0,graph)
    with pytest.raises(ValueError):verify_checkpoint(tmp_path,1,graph)
