"""TALP-10 PRO: isolated preprocessing, task-policy evaluation and paired gates.

This is a research prototype. No safe-improvement guarantee is attached to its
ensemble gate. Historical runners are retained in the legacy source archive.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from importlib.metadata import version as package_version
import json
import math
import platform
from pathlib import Path
import time

import gymnasium as gym
import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import talp10_core as core
from talp10_protocol import episode_records, file_hash, fit_preprocessing, grouped_split, write_json

VERSION = "talp10-pro-v2.2-20261005"
HERE = Path(__file__).resolve().parent
DEFAULT = {
    "datasets": list(core.DATASETS), "seeds": [501, 502, 503, 504, 505, 506, 507, 508],
    "split_seed": 20261005, "val_frac": .05, "test_frac": .05,
    "max_episodes": None,
    "batch": 1024, "hidden": 256, "depth": 3, "task_heads": 3, "world_members": 4,
    "lr": 3e-4, "world_lr": 1e-3,
    "steps": {"task": 150000, "world": 60000, "value": 60000, "proposal": 30000},
    "log_every": 10000, "wv_radius": .3, "cand_radius": .15, "candidates": 16,
    "kappa": .5, "value_gamma": 1., "value_mode": "task_fqe", "proposal_time": True,
    "termination_loss": "balanced_corrected",
    "p_edit": .1, "edit_budget": .1, "gate_margin": 0.,
    "modes": ["bc1", "task", "random_p10", "wvta_p10", "wvta_all", "planq_p10", "plan_p10", "plan_all", "guard_p10", "guard_all"],
    "eval_episodes": 100, "eval_chunk": 20, "validation_seed0": 1810000, "test_seed0": 2810000,
}
VALID_MODES = set(DEFAULT["modes"])


def stable_hash(x: dict) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def configuration(path: Path | None, smoke: bool = False) -> dict:
    cfg = copy.deepcopy(DEFAULT)
    supplied = {}
    if path:
        supplied = json.loads(path.read_text(encoding="utf-8"))
        if set(supplied) - set(cfg):
            raise ValueError(f"Unknown config keys: {set(supplied)-set(cfg)}")
        cfg.update(supplied)
    if smoke:
        cfg.update(datasets=cfg["datasets"] if "datasets" in supplied else [cfg["datasets"][0]],
                   seeds=cfg["seeds"] if "seeds" in supplied else cfg["seeds"][:2], batch=16, hidden=32, depth=2,
                   steps={k: 4 for k in DEFAULT["steps"]}, eval_episodes=2, eval_chunk=2, log_every=4)
        cfg["max_episodes"] = min(cfg["max_episodes"] or 128,128)
    if cfg["max_episodes"] is not None and (not isinstance(cfg["max_episodes"],int) or cfg["max_episodes"]<3):
        raise ValueError("max_episodes must be null or an integer >=3")
    if not cfg["datasets"] or not set(cfg["datasets"]) <= set(core.DATASETS):
        raise ValueError("Unknown/empty dataset list")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Require distinct training seeds")
    if "task" not in cfg["modes"] or not set(cfg["modes"]) <= VALID_MODES or len(set(cfg["modes"])) != len(cfg["modes"]):
        raise ValueError("Unknown/duplicate modes or missing task baseline")
    if cfg["value_mode"] not in ("task_fqe", "behavior_mc") or not 0 < cfg["value_gamma"] <= 1:
        raise ValueError("Invalid value target")
    if cfg["termination_loss"] not in ("balanced_corrected", "unweighted"):
        raise ValueError("Invalid termination loss")
    if cfg["world_members"] < 2 or cfg["candidates"] < 5 or cfg["task_heads"] < 1:
        raise ValueError("Require >=2 world members, >=5 candidates and >=1 task head")
    if set(cfg["steps"]) != set(DEFAULT["steps"]) or any(int(v) != v or v < 1 for v in cfg["steps"].values()):
        raise ValueError("Require positive integer steps for every phase")
    if any(cfg[k] < 1 for k in ("batch", "hidden", "depth", "eval_episodes", "eval_chunk", "log_every")):
        raise ValueError("Invalid batch/network/evaluation size")
    if not 0 <= cfg["p_edit"] <= 1 or not 0 <= cfg["edit_budget"] <= 1:
        raise ValueError("Edit fractions must lie in [0,1]")
    if any(cfg[k] < 0 for k in ("kappa", "gate_margin", "wv_radius", "cand_radius")):
        raise ValueError("Radii/penalties must be nonnegative")
    if not isinstance(cfg["proposal_time"], bool):
        raise ValueError("proposal_time must be a JSON boolean")
    va = set(range(cfg["validation_seed0"], cfg["validation_seed0"] + cfg["eval_episodes"]))
    te = set(range(cfg["test_seed0"], cfg["test_seed0"] + cfg["eval_episodes"]))
    if va & te:
        raise ValueError("Validation/test online reset seeds overlap")
    return cfg


def directory(root: Path, name: str) -> Path:
    return root / core.DATASETS[name] / "data"


def load_data(name: str, cfg: dict, root: Path, dev: torch.device) -> core.Data:
    folder = directory(root, name)
    records = episode_records(folder)
    labels, manifest = grouped_split(records, cfg["split_seed"], cfg["val_frac"], cfg["test_frac"])
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    spec = json.loads(metadata["eval_env_spec"] if "eval_env_spec" in metadata else metadata["env_spec"])
    t_max = int(spec["max_episode_steps"])
    if any(r["length"] > t_max for r in records):
        raise ValueError("Episode longer than declared finite horizon")
    if any(r["truncated"] and not r["terminated"] and r["length"] < t_max for r in records):
        raise ValueError("Early truncation: explicitly define partial-episode targets before training")
    collection_seeds = {r["seed"] for r in records if r["seed"] is not None}
    for key in ("validation_seed0", "test_seed0"):
        if collection_seeds & set(range(cfg[key], cfg[key] + cfg["eval_episodes"])):
            raise ValueError("Evaluation reset seed overlaps offline collection")
    # Keep the original group split, then choose bounded complete groups within
    # each split for smoke/pilot. Selection is independent of rewards and seed.
    cap = cfg["max_episodes"]
    if cap is not None and len(records)>cap:
        nv,nt = max(1,round(cap*cfg["val_frac"])),max(1,round(cap*cfg["test_frac"]))
        quotas = {"train":cap-nv-nt,"validation":nv,"test":nt}
        selected_ids = set()
        for label,quota in quotas.items():
            groups = [(key,g["episode_ids"]) for key,g in manifest["groups"].items() if g["split"]==label]
            groups.sort(key=lambda g:hashlib.sha256(f"subset:{cfg['split_seed']}:{g[0]}".encode()).hexdigest())
            kept = 0
            for _,ids in groups:
                if kept+len(ids)<=quota:
                    selected_ids.update(ids); kept+=len(ids)
            if kept==0: raise ValueError("Episode cap is too small for complete groups in every split")
        selected = [i for i,r in enumerate(records) if r["id"] in selected_ids]
        records,labels = [records[i] for i in selected],labels[selected]
        manifest = {"parent_split_sha256":manifest["sha256"],"split_seed":cfg["split_seed"],
                    "max_episodes":cap,"selection":"reward-independent hash; complete groups within original split",
                    "episodes":{s:[r["id"] for r,l in zip(records,labels) if l==s] for s in quotas},
                    "transitions":{s:sum(r["length"] for r,l in zip(records,labels) if l==s) for s in quotas}}
        manifest["sha256"] = stable_hash(manifest)
    n = sum(r["length"] for r in records)
    with h5py.File(folder/"main_data.hdf5","r") as h5:
        first = h5[f"episode_{records[0]['id']}"]
        obs = np.empty((n,first["observations"].shape[1]),np.float32)
        nxt = np.empty_like(obs)
        actions = np.empty((n,first["actions"].shape[1]),np.float32)
        rewards,rtg,tau = (np.empty(n,np.float32) for _ in range(3))
        done = np.empty(n,np.float32); truncated = np.empty(n,bool)
        offset = 0
        for r in records:
            ep = h5[f"episode_{r['id']}"]; length = r["length"]; sl = slice(offset,offset+length)
            observations = np.asarray(ep["observations"],np.float32)
            obs[sl],nxt[sl] = observations[:-1],observations[1:]
            actions[sl] = ep["actions"][:]
            reward = np.asarray(ep["rewards"],np.float64)
            rewards[sl] = reward
            total = 0.
            for t in range(length-1,-1,-1):
                total = float(reward[t])+cfg["value_gamma"]*total; rtg[offset+t] = total
            tau[sl] = t_max-np.arange(length,dtype=np.float32)
            done[sl],truncated[sl] = ep["terminations"][:],ep["truncations"][:]
            offset += length
    # Returns remain within their source episodes. They are labels, not inputs.
    transition_labels = np.concatenate([np.full(r["length"], label) for r, label in zip(records, labels)])
    indices = {s: np.flatnonzero(transition_labels == s) for s in ("train", "validation", "test")}
    norm = fit_preprocessing(obs, rewards, rtg, indices["train"])
    space = json.loads(metadata["action_space"])
    low, high = np.asarray(space["low"], np.float32), np.asarray(space["high"], np.float32)
    if not np.all(high > low) or np.any(actions < low-1e-5) or np.any(actions > high+1e-5):
        raise ValueError("Invalid action bounds/data")
    D = core.Data()
    D.name, D.dsid, D.spec, D.t_max = name, core.DATASETS[name], spec, t_max
    D.n, D.obs_dim, D.act_dim = len(actions), obs.shape[1], actions.shape[1]
    D.obs_mean, D.obs_std = norm["obs_mean"], norm["obs_std"]
    D.rs, D.vs, D.low, D.high = norm["reward_scale"], norm["rtg_scale"], low, high
    f = lambda x: torch.as_tensor(x, device=dev)
    for array in (obs,nxt):
        for start in range(0,n,4096):
            block = array[start:start+4096]
            block -= D.obs_mean; block /= D.obs_std
            np.clip(block,-20,20,out=block)
    D.obs,D.nxt = f(obs),f(nxt)
    D.act = f((2*(actions-low)/(high-low)-1).clip(-1,1))
    D.rew, D.rtg = f(rewards / D.rs), f(rtg / D.vs)
    D.done,D.truncated,D.tau = f(done),f(truncated),f(tau)
    D.indices, D.split, D.records = indices, manifest, records
    D.ref = core.REFS[name.split("-")[0]]
    D.provenance = {"dataset_id": D.dsid, "data_sha256": file_hash(folder/"main_data.hdf5"),
                    "metadata_sha256": file_hash(folder/"metadata.json"), "split_sha256": manifest["sha256"]}
    return D


class TALPPro(nn.Module):
    def __init__(self, D: core.Data, cfg: dict):
        super().__init__()
        seeds = cfg["seeds"]
        S, K, E, d, a = len(seeds), cfg["task_heads"], cfg["world_members"], D.obs_dim, D.act_dim
        self.S, self.K, self.E, self.d, self.a = S, K, E, d, a
        gs = lambda per: [sd*64+p for sd in seeds for p in range(per)]
        def net(per, i, o, salt, **kw):
            return core.BMLP(S*per, i, o, cfg["hidden"], cfg["depth"], gs(per), salt, **kw)
        self.task = net(K,d,a,1,tanh_out=True)
        self.world = net(E,d+a,d+2,2)
        self.qta = net(2,d+a+2,1,4)
        self.qtarget = copy.deepcopy(self.qta).requires_grad_(False)
        self.vta = net(2,d+2,1,3) if cfg["value_mode"] == "behavior_mc" else None
        self.wvta = net(1,d+2 if cfg["proposal_time"] else d,a,7,out_scale=.1)
        self.R, self.kappa, self.t_max, self.rs, self.vs = cfg["wv_radius"], cfg["kappa"], float(D.t_max), D.rs, D.vs
        self.gamma, self.value_mode, self.proposal_time = cfg["value_gamma"], cfg["value_mode"], cfg["proposal_time"]
        rate = float(D.done[D.indices["train"]].mean())
        weight = min(200., (1-rate)/max(rate,1e-6)) if cfg["termination_loss"]=="balanced_corrected" else 1.
        # Weighted BCE estimates tilted odds. Subtract log(weight) at prediction.
        # This algebra removes the training-prior tilt; calibration is empirical.
        self.register_buffer("termination_weight",torch.tensor(max(weight,1e-6)))
        noise = torch.stack([torch.randn(cfg["candidates"]-5,a,generator=torch.Generator().manual_seed(sd*31+13)) for sd in seeds])
        self.register_buffer("noise",noise/noise.norm(dim=-1,keepdim=True).clamp_min(1e-8)*cfg["cand_radius"]*math.sqrt(a))
        self.register_buffer("betas",torch.tensor([.25,.5,.75,1.]))

    def heads(self,o):
        S,M,_ = o.shape
        return self.task(core.grouped(o,self.K)).view(S,self.K,M,self.a)

    def tau_feat(self,tau):
        tau = tau.clamp(min=0)
        return torch.stack((tau/self.t_max,torch.log1p(tau)/math.log1p(self.t_max)),-1)

    def q_members(self,o,a,tau,target=False):
        S,M,_ = o.shape
        net = self.qtarget if target else self.qta
        q = net(core.grouped(torch.cat((o,a,self.tau_feat(tau)),-1),2)).view(S,2,M)
        return q * (tau>0).unsqueeze(1)

    def q_ta(self,o,a,tau):
        return self.q_members(o,a,tau).mean(1)

    def value(self,o,tau):
        if self.value_mode == "task_fqe":
            return self.q_ta(o,self.heads(o).mean(1),tau)
        S,M,_ = o.shape
        return self.vta(core.grouped(torch.cat((o,self.tau_feat(tau)),-1),2)).view(S,2,M).mean(1)*(tau>0)

    def world_out(self,o,a):
        S,M,_ = o.shape
        out = self.world(core.grouped(torch.cat((o,a),-1),self.E)).view(S,self.E,M,self.d+2)
        return (o.unsqueeze(1)+out[...,:self.d]).clamp(-20,20),out[...,self.d],out[...,self.d+1]-self.termination_weight.log()

    def score_members(self,o,a,tau):
        S,M,_ = o.shape
        nx,r,lg = self.world_out(o,a)
        tn = (tau-1).clamp(min=0).unsqueeze(1).expand(S,self.E,M)
        v = self.value(nx.reshape(S,self.E*M,self.d),tn.reshape(S,self.E*M)).view(S,self.E,M)
        return r*self.rs+self.gamma*(1-torch.sigmoid(lg))*v*self.vs

    def J(self,o,a,tau):
        j = self.score_members(o,a,tau)
        return j.mean(1)-self.kappa*j.std(1,unbiased=False)

    def proposal(self,o,base,tau):
        x = torch.cat((o,self.tau_feat(tau)),-1) if self.proposal_time else o
        return (base+self.R*torch.tanh(self.wvta(x))).clamp(-1,1)

    def candidates(self,o,task,tau):
        wv = self.proposal(o,task,tau)
        path = task.unsqueeze(2)+self.betas.view(1,1,-1,1)*(wv-task).unsqueeze(2)
        rnd = (task.unsqueeze(2)+self.noise.unsqueeze(1)).clamp(-1,1)
        return torch.cat((task.unsqueeze(2),path,rnd),2)


def paired_gate(j: torch.Tensor, kappa: float, margin: float) -> tuple[torch.Tensor, torch.Tensor]:
    """j [S,E,N,C]; shared member error cancels before dispersion penalty."""
    delta = j-j[...,:1]
    proxy = delta.mean(1)-kappa*delta.std(1,unbiased=False)-margin
    proxy = proxy.clone(); proxy[...,0] = 0.
    gain,k = proxy.max(-1)
    return torch.where(gain>0,k,torch.zeros_like(k)),gain


def train(D: core.Data,cfg: dict,dev: torch.device) -> tuple[TALPPro,dict]:
    m = TALPPro(D,cfg).to(dev)
    S,K,E,B = m.S,m.K,m.E,cfg["batch"]
    tr = [D.indices["train"]]*S
    rng = np.random.default_rng(cfg["split_seed"]+99)
    va = rng.choice(D.indices["validation"],min(8192,len(D.indices["validation"])),replace=False)
    vidx = torch.as_tensor(np.tile(va,(S,1)),device=dev)
    report = {"seconds":{},"validation":{},"train_transitions_per_seed":[len(tr[0])]*S,
              "preprocessing_fit_split":"train","value_target":cfg["value_mode"]}

    def loop(phase,params,step):
        opt = torch.optim.Adam(params,lr=cfg["world_lr"] if phase=="world" else cfg["lr"])
        t0 = time.time()
        for it in range(1,cfg["steps"][phase]+1):
            opt.zero_grad(set_to_none=True)
            loss = step(it); loss.backward(); opt.step()
            if phase=="value":
                with torch.no_grad():
                    for target,p in zip(m.qtarget.parameters(),m.qta.parameters()):
                        target.lerp_(p,.005)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{phase} loss is nonfinite")
            if it==cfg["steps"][phase] or it%cfg["log_every"]==0:
                print(f"{D.name} {phase} {it}/{cfg['steps'][phase]} loss={float(loss):.6g}",flush=True)
        report["seconds"][phase] = time.time()-t0

    samp = core.Sampler(tr,cfg["seeds"],dev,1)
    def bc(it):
        idx = samp(K*B).view(S*K,B)
        return F.mse_loss(m.task(D.obs[idx]),D.act[idx])
    loop("task",m.task.parameters(),bc)
    m.task.requires_grad_(False)
    with torch.no_grad():
        report["validation"]["task_rmse"] = ((m.heads(D.obs[vidx]).mean(1)-D.act[vidx])**2).mean((1,2)).sqrt().tolist()
        task_now = torch.empty(S,D.n,D.act_dim,device=dev); task_next = torch.empty_like(task_now)
        for start in range(0,D.n,8192):
            sl = slice(start,min(start+8192,D.n))
            task_now[:,sl] = m.heads(D.obs[sl].unsqueeze(0).expand(S,-1,-1)).mean(1)
            task_next[:,sl] = m.heads(D.nxt[sl].unsqueeze(0).expand(S,-1,-1)).mean(1)
    samp = core.Sampler(tr,cfg["seeds"],dev,2)
    def world(it):
        idx = samp(E*B).view(S*E,B); o = D.obs[idx]
        out = m.world(torch.cat((o,D.act[idx]),-1))
        return F.mse_loss(out[...,:m.d],D.nxt[idx]-o)+F.mse_loss(out[...,m.d],D.rew[idx])+.1*F.binary_cross_entropy_with_logits(out[...,m.d+1],D.done[idx],pos_weight=m.termination_weight)
    loop("world",m.world.parameters(),world)
    m.world.requires_grad_(False)
    with torch.no_grad():
        nx,r,lg = m.world_out(D.obs[vidx],D.act[vidx]); p = lg.sigmoid().mean(1)
        positive = D.done[vidx]>.5
        train_rate = float(D.done[D.indices["train"]].mean())
        def conditional_mean(values, mask):
            return [float(values[s][mask[s]].mean()) if mask[s].any() else None for s in range(S)]
        report["validation"].update(world_next_rmse=((nx.mean(1)-D.nxt[vidx])**2).mean((1,2)).sqrt().tolist(),
            termination_brier=((p-D.done[vidx])**2).mean(1).tolist(),
            termination_brier_constant_train_prevalence=((D.done[vidx]-train_rate)**2).mean(1).tolist(),
            termination_prob_on_positive=conditional_mean(p,positive),
            termination_prob_on_negative=conditional_mean(p,~positive),
            termination_positive_count=positive.sum(1).tolist(),
            termination_prevalence=D.done[vidx].mean(1).tolist(),
            world_reward_rmse_raw=((r.mean(1)-D.rew[vidx])**2).mean(1).sqrt().mul(D.rs).tolist())
    samp = core.Sampler(tr,cfg["seeds"],dev,3)
    params = list(m.qta.parameters())+(list(m.vta.parameters()) if m.vta is not None else [])
    def value_loss(it):
        idx = samp(2*B)
        if cfg["value_mode"]=="behavior_mc":
            flat = idx.reshape(S*2,B)
            q = m.qta(torch.cat((D.obs[flat],D.act[flat],m.tau_feat(D.tau[flat])),-1)).squeeze(-1)
            v = m.vta(torch.cat((D.obs[flat],m.tau_feat(D.tau[flat])),-1)).squeeze(-1)
            return F.mse_loss(q,D.rtg[flat])+F.mse_loss(v,D.rtg[flat])
        with torch.no_grad():
            an = core.gather_seed(task_next,idx)
            qn = m.q_members(D.nxt[idx],an,D.tau[idx]-1,target=True).mean(1)
            y = D.rew[idx]*(D.rs/D.vs)+cfg["value_gamma"]*(1-D.done[idx])*qn
        flat = idx.reshape(S*2,B)
        q = m.qta(torch.cat((D.obs[flat],D.act[flat],m.tau_feat(D.tau[flat])),-1)).squeeze(-1)
        return F.mse_loss(q,y.reshape(S*2,B))
    loop("value",params,value_loss)
    m.qta.requires_grad_(False)
    if m.vta is not None:
        m.vta.requires_grad_(False)
    with torch.no_grad():
        o,a,tau = D.obs[vidx],D.act[vidx],D.tau[vidx]
        q = m.q_ta(o,a,tau)
        if cfg["value_mode"]=="task_fqe":
            nxtq = m.q_ta(D.nxt[vidx],core.gather_seed(task_next,vidx),tau-1)
            target = D.rew[vidx]*(D.rs/D.vs)+cfg["value_gamma"]*(1-D.done[vidx])*nxtq
            key = "task_fqe_bellman_rmse_raw"
        else:
            target,key = D.rtg[vidx],"behavior_mc_q_rmse_raw"
        report["validation"][key] = ((q-target)**2).mean(1).sqrt().mul(D.vs).tolist()
    samp = core.Sampler(tr,cfg["seeds"],dev,6)
    def proposal(it):
        idx = samp(B); o = D.obs[idx]; tau = D.tau[idx]
        base = core.gather_seed(task_now,idx)
        a = m.proposal(o,base,tau); j = m.J(o,a,tau)
        scale = 2.5/j.abs().mean(1,keepdim=True).detach().clamp_min(1e-6)
        return (-(scale*j).mean(1)+(a-D.act[idx]).square().mean((1,2))).sum()
    loop("proposal",m.wvta.parameters(),proposal)
    m.wvta.requires_grad_(False); m.eval()
    report["parameters"] = sum(p.numel() for p in m.parameters())
    return m,report


@torch.no_grad()
def action(m: TALPPro,mode: str,o: torch.Tensor,t: int,sched: torch.Tensor,rchoice: torch.Tensor,
           edits: torch.Tensor,cfg: dict):
    S,N,_ = o.shape; h = m.heads(o); base = h.mean(1)
    none = torch.zeros(S,N,dtype=torch.bool,device=o.device)
    if mode=="bc1": return h[:,0],none
    if mode=="task": return base,none
    tau = torch.full((S,N),m.t_max-t,device=o.device)
    mask = torch.ones_like(none) if mode.endswith("_all") else sched.unsqueeze(0).expand(S,N)
    if not mask.any(): return base,none
    if mode.startswith("wvta"):
        candidate = m.proposal(o,base,tau)
    else:
        cand = m.candidates(o,base,tau); C = cand.shape[2]
        oc = o.unsqueeze(2).expand(S,N,C,m.d).reshape(S,N*C,m.d)
        ac = cand.reshape(S,N*C,m.a); tc = tau.unsqueeze(2).expand(S,N,C).reshape(S,N*C)
        if mode=="random_p10": k = rchoice.unsqueeze(0).expand(S,N)
        elif mode.startswith("planq"): k = m.q_ta(oc,ac,tc).reshape(S,N,C).argmax(-1)
        elif mode.startswith("guard"):
            j = m.score_members(oc,ac,tc).view(S,m.E,N,C)
            k,_ = paired_gate(j,cfg["kappa"],cfg["gate_margin"])
            # Prefix budget: edits after any live prefix <= floor(budget * steps).
            mask = mask & (edits < math.floor(cfg["edit_budget"]*(t+1)+1e-9))
        else: k = m.J(oc,ac,tc).reshape(S,N,C).argmax(-1)
        candidate = cand.gather(2,k.reshape(S,N,1,1).expand(S,N,1,m.a)).squeeze(2)
    changed = (candidate-base).abs().amax(-1)>1e-7
    return torch.where(mask.unsqueeze(-1),candidate,base),mask & changed


def summarize(res: dict,ref: tuple) -> dict:
    out = {}
    for mode,v in res.items():
        R = np.asarray(v["returns"]); norm = 100*(R-ref[0])/(ref[1]-ref[0]); seedmean = norm.mean(1)
        row = {"norm_mean":float(seedmean.mean()),"norm_sd_seed":float(seedmean.std(ddof=1)) if len(seedmean)>1 else None,
               "norm_ci_seed":core.boot_ci(seedmean),"norm_iqm_seed":core.iqm(seedmean),
               "terminal_rate":float(np.mean(v["terminated"])),
               "edit_rate":float(np.asarray(v["edits"]).sum()/np.asarray(v["lengths"]).sum())}
        if mode!="task":
            base = np.asarray(res["task"]["returns"])
            delta = 100*(R-base)/(ref[1]-ref[0]); ds = delta.mean(1)
            row.update(paired_delta_norm=float(ds.mean()),paired_delta_ci_seed=core.boot_ci(ds),
                       paired_delta_seed=ds.tolist(),seeds_improved=int((ds>0).sum()),
                       paired_episode_delta_p05=float(np.quantile(delta,.05)))
        out[mode] = row
    return out


def evaluate(m: TALPPro,D: core.Data,cfg: dict,dev: torch.device,phase: str) -> dict:
    S,N,chunk = m.S,cfg["eval_episodes"],min(cfg["eval_chunk"],cfg["eval_episodes"])
    seed0 = cfg["validation_seed0"] if phase=="validation" else cfg["test_seed0"]
    envs = [gym.make(D.spec["id"],max_episode_steps=D.t_max,**D.spec.get("kwargs",{})) for _ in range(S*chunk)]
    mean,std = torch.as_tensor(D.obs_mean,device=dev),torch.as_tensor(D.obs_std,device=dev)
    sched = np.stack([np.random.default_rng(seed0+500000+n).random(D.t_max)<cfg["p_edit"] for n in range(N)])
    random = np.stack([np.random.default_rng(seed0+700000+n).integers(1,cfg["candidates"],D.t_max) for n in range(N)])
    result = {}
    try:
        for mode in cfg["modes"]:
            t0 = time.time()
            R = np.zeros((S,N)); L = np.zeros((S,N),int); TE = np.zeros((S,N),bool); TR = np.zeros_like(TE); ED = np.zeros((S,N),int)
            for start in range(0,N,chunk):
                nc = min(chunk,N-start)
                obs = np.stack([envs[s*chunk+j].reset(seed=seed0+start+j)[0] for s in range(S) for j in range(nc)]).astype(np.float32)
                alive = np.ones((S,nc),bool); edits = torch.zeros((S,nc),device=dev,dtype=torch.long)
                for t in range(D.t_max):
                    if not alive.any(): break
                    o = ((torch.as_tensor(obs,device=dev)-mean)/std).clamp(-20,20).view(S,nc,-1)
                    a,changed = action(m,mode,o,t,torch.as_tensor(sched[start:start+nc,t],device=dev),
                                      torch.as_tensor(random[start:start+nc,t],device=dev),edits,cfg)
                    ae = (D.low+.5*(a.double().cpu().numpy()+1)*(D.high-D.low)).astype(np.float32)
                    ed = changed.cpu().numpy() & alive
                    edits += torch.as_tensor(ed,device=dev)
                    for s,j in zip(*np.nonzero(alive)):
                        ob,r,te,tr,_ = envs[s*chunk+j].step(ae[s,j]); obs[s*nc+j] = ob
                        R[s,start+j] += r; L[s,start+j] += 1; ED[s,start+j] += int(ed[s,j])
                        if te or tr:
                            alive[s,j] = False; TE[s,start+j] = te; TR[s,start+j] = tr
            result[mode] = {"returns":R.tolist(),"lengths":L.tolist(),"terminated":TE.astype(int).tolist(),
                            "truncated":TR.astype(int).tolist(),"edits":ED.tolist(),"seconds":time.time()-t0}
            print(f"{D.name} {phase} {mode}: raw_return={R.mean():.3f} terminal={TE.mean():.3f}",flush=True)
    finally:
        for env in envs: env.close()
    return {"phase":phase,"reset_seeds":list(range(seed0,seed0+N)),"modes":result,"summary":summarize(result,D.ref),
            "uncertainty_unit":"training seed, conditional on fixed paired reset panel; p05 is descriptive, not CVaR/CI"}


def provenance(cfg: dict,root: Path) -> dict:
    src = {p.name:file_hash(p) for p in (HERE/"talp10_pro.py",HERE/"talp10_protocol.py",HERE/"talp10_core.py")}
    data = {name:{"data_sha256":file_hash(directory(root,name)/"main_data.hdf5"),
                 "metadata_sha256":file_hash(directory(root,name)/"metadata.json")} for name in cfg["datasets"]}
    packages = {name:package_version(name) for name in ("torch","numpy","h5py","gymnasium","mujoco")}
    return {"version":VERSION,"config":cfg,"source_sha256":src,"datasets":data,"packages":packages}


def verify_frozen(cfg: dict,root: Path,frozen: Path) -> str:
    spec = json.loads(frozen.read_text(encoding="utf-8"))
    actual = provenance(cfg,root)
    if spec.get("signature")!=stable_hash(actual) or spec.get("protocol")!=actual:
        raise ValueError("Frozen protocol differs from current config/source/data; final test refused")
    return spec["signature"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["train","freeze","test"])
    p.add_argument("--config",type=Path); p.add_argument("--smoke",action="store_true")
    p.add_argument("--data-root",type=Path,default=HERE.parents[2]/"data_minari")
    p.add_argument("--out",type=Path,default=HERE.parents[2]/"experiments"/"logs"/"paper_pro_20261005"/"pilot")
    p.add_argument("--frozen",type=Path); p.add_argument("--checkpoint",type=Path)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads",type=int,default=4)
    args = p.parse_args(); cfg = configuration(args.config,args.smoke)
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    if args.command=="freeze":
        if args.smoke: raise ValueError("Smoke configuration cannot be frozen for final confirmation")
        spec = provenance(cfg,args.data_root)
        dest = args.out/"frozen_protocol.json"
        if dest.exists(): raise FileExistsError(dest)
        write_json(dest,{"signature":stable_hash(spec),"protocol":spec,
                         "status":"protocol frozen; no benchmark claim yet","created_unix":time.time()})
        print(dest); return
    sig = verify_frozen(cfg,args.data_root,args.frozen) if args.frozen else stable_hash(provenance(cfg,args.data_root))
    if args.command=="test" and (not args.frozen or not args.checkpoint or args.smoke):
        raise ValueError("Final test requires frozen protocol and compatible checkpoint; smoke is validation only")
    if args.command=="test":
        ck = torch.load(args.checkpoint,map_location="cpu",weights_only=False)
        if ck.get("signature")!=sig or ck.get("config")!=cfg or ck.get("smoke"):
            raise ValueError("Checkpoint was trained under a different or smoke protocol")
        names = [ck["dataset"]]
    else:
        names = cfg["datasets"]
    for name in names:
        dest = args.out/f"{name}_{'validation' if args.command=='train' else 'test'}.json"
        if dest.exists() or (args.command=="train" and (args.out/f"{name}.pt").exists()):
            raise FileExistsError(f"Refusing to overwrite {dest}")
        D = load_data(name,cfg,args.data_root,dev)
        if args.command=="train":
            m,rep = train(D,cfg,dev)
            args.out.mkdir(parents=True,exist_ok=True)
            torch.save({"version":VERSION,"model":m.state_dict(),"dataset":name,"config":cfg,"signature":sig,
                        "data":D.provenance,"smoke":args.smoke,"obs_mean":D.obs_mean,"obs_std":D.obs_std,"rs":D.rs,"vs":D.vs},args.out/f"{name}.pt")
        else:
            if ck["data"]!=D.provenance: raise ValueError("Checkpoint data/split hashes changed")
            m = TALPPro(D,cfg).to(dev); m.load_state_dict(ck["model"]); m.eval(); rep = None
        ev = evaluate(m,D,cfg,dev,"validation" if args.command=="train" else "test")
        write_json(dest,{"version":VERSION,"config":cfg,"signature":sig,"smoke":args.smoke,"data":D.provenance,
                         "split":D.split,"train":rep,"evaluation":ev,"environment":{"python":platform.python_version(),
                         "torch":str(torch.__version__),"gymnasium":gym.__version__,"device":str(dev)}})
        del m,D
        if dev.type=="cuda": torch.cuda.empty_cache()


if __name__=="__main__":
    main()
