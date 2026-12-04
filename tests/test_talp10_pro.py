"""Scientific regression checks; synthetic results are not benchmark scores."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

import talp10_core as core
import talp10_pro as pro
from talp10_protocol import episode_records, fit_preprocessing, grouped_split


def small_data():
    D = core.Data()
    rng = np.random.default_rng(72)
    D.obs = torch.tensor(rng.normal(size=(48,3)),dtype=torch.float32)
    D.nxt = D.obs+.02
    D.act = torch.tensor(rng.uniform(-1,1,size=(48,2)),dtype=torch.float32)
    D.done = torch.zeros(48); D.done[::4] = 1
    D.rew = torch.ones(48); D.rtg = torch.ones(48)*2
    D.tau = torch.tensor(np.tile([4.,3.,2.,1.],12),dtype=torch.float32)
    D.n,D.obs_dim,D.act_dim,D.t_max,D.rs,D.vs,D.name = 48,3,2,4,1.,2.,"synthetic"
    D.indices = {"train":np.arange(32),"validation":np.arange(32,40),"test":np.arange(40,48)}
    cfg = copy.deepcopy(pro.DEFAULT)
    cfg.update(seeds=[51,52],hidden=8,depth=1,batch=4,steps={k:2 for k in cfg["steps"]},log_every=2)
    return D,cfg


def test_preprocessing_ignores_all_holdout_targets_and_features():
    x = np.arange(80,dtype=np.float32).reshape(40,2)
    r = np.arange(40,dtype=np.float32); rtg = r*4
    idx = np.arange(30)
    first = fit_preprocessing(x,r,rtg,idx)
    x[30:] = 1e8; r[30:] = -1e8; rtg[30:] = 1e8
    second = fit_preprocessing(x,r,rtg,idx)
    for k in first:
        np.testing.assert_equal(first[k],second[k])


def test_chunked_preprocessing_matches_full_train_statistics():
    rng = np.random.default_rng(19)
    obs = rng.normal(size=(13000,7)).astype(np.float32)
    rewards = rng.normal(0,3,13000).astype(np.float32)
    rtg = rng.normal(2000,50,13000).astype(np.float32)
    idx = rng.choice(13000,11000,replace=False)
    result = fit_preprocessing(obs,rewards,rtg,idx)
    np.testing.assert_allclose(result["obs_mean"],obs[idx].mean(0,dtype=np.float64),rtol=1e-6,atol=1e-8)
    np.testing.assert_allclose(result["obs_std"],obs[idx].std(0,dtype=np.float64),rtol=1e-6)
    assert result["reward_scale"]==pytest.approx(rewards[idx].std(dtype=np.float64),rel=1e-12)
    assert result["rtg_scale"]==pytest.approx(rtg[idx].std(dtype=np.float64),rel=1e-12)


def test_duplicate_content_initials_and_resets_remain_grouped():
    records = [{"id":i,"seed":i,"length":4,"content_sha256":str(i),"initial_sha256":str(i+300)} for i in range(150)]
    records[1]["content_sha256"] = records[0]["content_sha256"]
    records[2]["initial_sha256"] = records[1]["initial_sha256"]
    records[3]["seed"] = records[2]["seed"]
    labels,manifest = grouped_split(records)
    assert len(set(labels[:4]))==1
    again,other = grouped_split(records)
    np.testing.assert_array_equal(labels,again)
    assert manifest["sha256"]==other["sha256"]
    assert set(labels)=={"train","validation","test"}


def test_group_hash_is_shared_across_quality_levels():
    records = [{"id":i,"seed":i,"length":4,"content_sha256":str(i),"initial_sha256":str(i+300)} for i in range(150)]
    modified = copy.deepcopy(records[:130])
    for r in modified:
        r["content_sha256"] += "different-actions"
    a,_ = grouped_split(records); b,_ = grouped_split(modified)
    np.testing.assert_array_equal(a[:130],b)


def test_t_plus_one_and_early_boundary_validation(tmp_path):
    path = tmp_path/"main_data.hdf5"
    with h5py.File(path,"w") as f:
        g = f.create_group("episode_0"); g.attrs["id"] = 0
        g.create_dataset("observations",data=np.zeros((5,3)))
        g.create_dataset("actions",data=np.zeros((4,2)))
        g.create_dataset("rewards",data=np.ones(4))
        g.create_dataset("terminations",data=[False,False,False,False])
        g.create_dataset("truncations",data=[False,False,False,True])
    assert episode_records(tmp_path)[0]["length"]==4
    with h5py.File(path,"r+") as f:
        f["episode_0/terminations"][1] = True
    with pytest.raises(ValueError,match="boundary"):
        episode_records(tmp_path)


def test_sampler_only_draws_declared_training_transitions():
    sampler = core.Sampler([np.arange(10),np.arange(10)],[51,52],torch.device("cpu"),1)
    idx = sampler(2000).numpy()
    assert idx.min()>=0 and idx.max()<10


def test_streamed_loader_keeps_episode_targets_and_declared_subset(tmp_path):
    folder = tmp_path/"mujoco/hopper/medium-v0/data"
    folder.mkdir(parents=True)
    with h5py.File(folder/"main_data.hdf5","w") as f:
        for i in range(150):
            g = f.create_group(f"episode_{i}"); g.attrs["id"] = i; g.attrs["seed"] = i
            g.create_dataset("observations",data=np.full((5,3),float(i))+np.arange(5)[:,None]/10)
            g.create_dataset("actions",data=np.zeros((4,2),np.float32))
            g.create_dataset("rewards",data=[1.,2.,3.,4.])
            g.create_dataset("terminations",data=[False]*4)
            g.create_dataset("truncations",data=[False,False,False,True])
    (folder/"metadata.json").write_text(json.dumps({"env_spec":json.dumps({"id":"Hopper-v5","max_episode_steps":4}),
        "action_space":json.dumps({"low":[-1.,-1.],"high":[1.,1.]})}))
    cfg = copy.deepcopy(pro.DEFAULT); cfg["max_episodes"] = 48
    D = pro.load_data("hopper-medium",cfg,tmp_path,torch.device("cpu"))
    assert len(D.records)==48 and D.n==48*4
    assert set(D.indices)=={"train","validation","test"}
    assert all(len(v)>0 for v in D.indices.values())
    assert len(set.union(*(set(v) for v in D.split["episodes"].values())))==48
    np.testing.assert_allclose(D.rtg.numpy()*D.vs,np.tile([10.,9.,7.,4.],48),rtol=1e-6)
    np.testing.assert_array_equal(D.tau.numpy(),np.tile([4.,3.,2.,1.],48))
    trainobs = D.obs[D.indices["train"]].numpy()
    np.testing.assert_allclose(trainobs.mean(0),np.zeros(3),atol=1e-6)
    np.testing.assert_allclose(trainobs.std(0),np.ones(3),atol=1e-6)


def test_training_weights_ignore_validation_and_test_labels():
    torch.set_num_threads(1)
    D,cfg = small_data()
    altered = copy.deepcopy(D)
    for field in ("rew","rtg","obs","nxt","act"):
        getattr(altered,field)[32:] = 90.
    altered.done[32:] = 1.
    a,_ = pro.train(D,cfg,torch.device("cpu"))
    b,_ = pro.train(altered,cfg,torch.device("cpu"))
    for key,x in a.state_dict().items():
        torch.testing.assert_close(x,b.state_dict()[key],rtol=0,atol=0)


@pytest.mark.parametrize("value_mode",["task_fqe","behavior_mc"])
def test_zero_horizon_and_last_step_have_no_future_value(value_mode):
    D,cfg = small_data(); cfg["value_mode"] = value_mode
    m = pro.TALPPro(D,cfg)
    o = torch.zeros(2,3,3); a = torch.zeros(2,3,2); tau = torch.zeros(2,3)
    assert torch.equal(m.value(o,tau),torch.zeros(2,3))
    assert torch.equal(m.q_ta(o,a,tau),torch.zeros(2,3))
    _,r,_ = m.world_out(o,a)
    torch.testing.assert_close(m.score_members(o,a,torch.ones_like(tau)),r*m.rs)


def test_gate_cancels_shared_member_error_and_abstains():
    j = torch.tensor([[[[20.,22.,19.]],[[40.,42.,39.]],[[60.,62.,59.]]]])
    k,gain = pro.paired_gate(j,3.,0.)
    assert k.item()==1 and gain.item()==pytest.approx(2.)
    k,_ = pro.paired_gate(j,3.,3.)
    assert k.item()==0
    bad = j.clone(); bad[...,1:] = bad[...,:1]-1
    k,_ = pro.paired_gate(bad,.5,0.)
    assert k.item()==0


def test_weighted_logit_correction_recovers_original_probability():
    p = torch.tensor([.001,.01,.1,.5,.9])
    weight = torch.tensor(200.)
    tilted_logit = torch.logit(p)+weight.log()
    recovered = (tilted_logit-weight.log()).sigmoid()
    torch.testing.assert_close(recovered,p)


def test_guard_obeys_budget_at_every_episode_prefix():
    class Model:
        t_max,d,a,E = 40,1,1,2
        def heads(self,o): return torch.zeros(1,1,o.shape[1],1)
        def candidates(self,o,base,tau): return torch.cat((base.unsqueeze(2),base.unsqueeze(2)+.1),2)
        def score_members(self,o,a,tau): return a[...,0].unsqueeze(1).expand(1,2,-1)*10
    m = Model(); cfg = copy.deepcopy(pro.DEFAULT); cfg["edit_budget"] = .1
    edits = torch.zeros(1,1,dtype=torch.long)
    for t in range(40):
        _,changed = pro.action(m,"guard_all",torch.zeros(1,1,1),t,torch.ones(1,dtype=torch.bool),torch.ones(1,dtype=torch.long),edits,cfg)
        edits += changed
        assert edits.item()<=int(.1*(t+1)+1e-9)
    assert edits.item()==4


def test_test_protocol_rejects_changed_code_or_data(monkeypatch,tmp_path):
    cfg = copy.deepcopy(pro.DEFAULT); actual = {"version":"test","config":cfg,"source_sha256":{"x":"abc"},"datasets":{}}
    frozen = tmp_path/"frozen.json"
    frozen.write_text(json.dumps({"signature":pro.stable_hash(actual),"protocol":actual}))
    monkeypatch.setattr(pro,"provenance",lambda *args:actual)
    assert pro.verify_frozen(cfg,Path("."),frozen)==pro.stable_hash(actual)
    actual["source_sha256"]["x"] = "changed"
    with pytest.raises(ValueError,match="refused"):
        pro.verify_frozen(cfg,Path("."),frozen)


def test_paired_ci_uses_training_seed_differences():
    res = {"task":{"returns":[[1.,2.],[3.,4.]],"terminated":[[0,0],[0,0]],"edits":[[0,0],[0,0]],"lengths":[[10,10],[10,10]]},
           "guard":{"returns":[[3.,4.],[5.,6.]],"terminated":[[0,0],[0,0]],"edits":[[1,1],[1,1]],"lengths":[[10,10],[10,10]]}}
    row = pro.summarize(res,(0,100))["guard"]
    assert row["paired_delta_norm"]==2.
    assert row["paired_delta_ci_seed"]==(2.,2.)
    assert row["edit_rate"]==.1


def test_configuration_rejects_overlapping_eval_seeds(tmp_path):
    path = tmp_path/"bad.json"
    path.write_text(json.dumps({"test_seed0":pro.DEFAULT["validation_seed0"]}))
    with pytest.raises(ValueError,match="overlap"):
        pro.configuration(path)


def test_smoke_respects_explicit_dataset_and_seed_selection(tmp_path):
    path = tmp_path/"smoke.json"
    datasets = ["hopper-medium","walker2d-medium","halfcheetah-medium","ant-medium"]
    path.write_text(json.dumps({"datasets":datasets,"seeds":[501,502,503]}))
    cfg = pro.configuration(path,smoke=True)
    assert cfg["datasets"]==datasets
    assert cfg["seeds"]==[501,502,503]
    assert set(cfg["steps"].values())=={4}
