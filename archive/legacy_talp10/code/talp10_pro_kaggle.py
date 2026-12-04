# -*- coding: utf-8 -*-
"""TALP-10 PRO trên Kaggle: điều phối train/validation, auto-resume, khối PASTE và tín hiệu cổng 6.

Runner này KHÔNG chứa thuật toán: load_data/train/evaluate lấy nguyên từ talp10_pro.py v2.2,
nên kết quả cùng schema với `talp10_pro.py train` và đọc được bằng summarize_talp10_pro.py.
Tiền đăng ký: research/prereg/PREREG_PRO_STRONG_BASELINE_KAGGLE_20261005.md. Chỉ dùng online
validation panel trong PLAN; không có lệnh test ở đây.

Cách dùng trên Kaggle (Accelerator GPU, Internet ON để pip cài gymnasium/mujoco):
  1. Add Data: (a) dataset chứa corpus minari_mujoco10 (make_minari10_zip.py);
     (b) dataset chứa 4 file talp10_pro_kaggle.py, talp10_pro.py, talp10_core.py, talp10_protocol.py.
  2. Cell:  !python /kaggle/input/<source-dataset>/talp10_pro_kaggle.py
     (hoặc copy 4 file vào /kaggle/working rồi chạy). Không đọc argv.
  3. Copy các khối giữa "TALP10PRO PASTE BEGIN" và "TALP10PRO PASTE END"
     (hoặc tải /kaggle/working/talp10_pro_kaggle/PASTE.txt) và dán lại.
Đổi cấu hình: đặt biến môi trường trước khi chạy, ví dụ
  os.environ["TALP10_PRO_PLAN"] = '{"config": {"datasets": ["hopper-medium"]}}'
Mọi thay đổi config làm đổi signature; kết quả khác signature không được resume hay gộp bảng.
Chạy tiếp phiên sau: thêm output phiên trước làm input; tập đã xong cùng signature được bỏ qua.
"""
from __future__ import annotations

import copy
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

VERSION = "talp10-pro-kaggle-v1-20261005"
ON_KAGGLE = Path("/kaggle/working").is_dir()
SOURCES = ("talp10_pro.py", "talp10_core.py", "talp10_protocol.py")

# Thiết kế đã khóa trong prereg. `config` là override của talp10_pro.DEFAULT.
PLAN = {
    "config": {
        "datasets": ["hopper-medium", "walker2d-medium", "halfcheetah-medium", "ant-medium"],
        "seeds": [501, 502, 503, 504, 505],
        "max_episodes": None,              # full corpus
        "eval_episodes": 50,
        "eval_chunk": 25,
        "validation_seed0": 5_810_000,     # block mới trong Panel registry; test 2.810.000 không đụng
    },
    "primary": "guard_p10",
    "controls": ["random_p10", "planq_p10"],
    "baseline_ratio": 0.9,                 # cổng B: task >= 0,9 × behavior norm (episode train)
    "coverage_tol": 0.02,                  # chênh edit rate primary/random tối đa để gọi là gần khớp
    "termination_tol": 0.05,
    "time_budget_h": 11.3,                 # Kaggle tối đa 12 h; dừng sạch trước đó
    "preflight": True,
    "out_dir": "/kaggle/working/talp10_pro_kaggle" if ON_KAGGLE else "talp10_pro_kaggle_out",
    "data_search": ["/kaggle/input", "../data_minari", "data_minari", "minari_mujoco10"],
    "source_search": ["/kaggle/input", "/kaggle/working"],
    "resume_search": ["/kaggle/input"],
    "threads": None,                       # None = số CPU của máy
}
REQ = {"gymnasium": "1.2.3", "mujoco": "3.2.3", "h5py": None}

T_START = time.time()
_LOG_FILE: Path | None = None


def log(msg: str = "") -> None:
    e = int(time.time() - T_START)
    line = f"[PRO {e // 3600:02d}:{e % 3600 // 60:02d}:{e % 60:02d}] {msg}"
    raw(line)


def raw(msg: str = "") -> None:
    """In không tiền tố (khối paste) và ghi run.log."""
    print(msg, flush=True)
    if _LOG_FILE is not None:
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


# ----------------------------------------------------------------------------- môi trường
def ensure_deps() -> None:
    from importlib.metadata import PackageNotFoundError, version
    need = []
    for pkg, ver in REQ.items():
        try:
            if ver and version(pkg) != ver:
                need.append(f"{pkg}=={ver}")
        except PackageNotFoundError:
            need.append(f"{pkg}=={ver}" if ver else pkg)
    if not need:
        return
    log(f"pip install {' '.join(need)}")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("pip install lỗi (bật Internet cho notebook?):\n" + r.stderr[-3000:])


def locate_sources(plan: dict) -> Path:
    """Thư mục chứa đủ 3 file PRO; ưu tiên cạnh file này. Thêm vào sys.path."""
    here = [Path(__file__).resolve().parent] if "__file__" in globals() else []
    bases = here + [Path.cwd()] + [Path(p) for p in plan["source_search"]]
    for base in bases:
        if not base.exists():
            continue
        cands = [base] if (base / SOURCES[0]).is_file() else sorted(p.parent for p in base.rglob(SOURCES[0]))
        for d in cands:
            if all((d / s).is_file() for s in SOURCES):
                if str(d) not in sys.path:
                    sys.path.insert(0, str(d))
                return d
    raise FileNotFoundError(f"Không tìm thấy {SOURCES} cạnh runner hoặc trong {plan['source_search']}")


def build_data_root(plan: dict, names: list[str], datasets: dict, out: Path) -> Path:
    """Gom các tập (có thể nằm nhiều input) vào một cây <root>/mujoco/<env>/<q>-v0/data bằng symlink."""
    found: dict[str, Path] = {}
    for base in map(Path, plan["data_search"]):
        if not base.exists():
            continue
        for h5 in base.rglob("main_data.hdf5"):
            parts = h5.parts
            if "mujoco" not in parts:
                continue
            i = len(parts) - 1 - parts[::-1].index("mujoco")
            if len(parts) - i == 5 and (h5.parent / "metadata.json").is_file():
                found.setdefault("/".join(parts[i:i + 3]), h5.parent)
    missing = [n for n in names if datasets[n] not in found]
    if missing:
        raise FileNotFoundError(f"Thiếu dữ liệu {missing}; đã tìm trong {plan['data_search']}")
    root = Path("/tmp/talp10_pro_data") if ON_KAGGLE else out / "data_root"
    for n in names:
        dst = root / datasets[n] / "data"
        dst.mkdir(parents=True, exist_ok=True)
        for fn in ("main_data.hdf5", "metadata.json"):
            if (dst / fn).exists():
                continue
            src = (found[datasets[n]] / fn).resolve()
            try:
                os.symlink(src, dst / fn)
            except OSError:
                import shutil
                shutil.copy2(src, dst / fn)
    return root


# ----------------------------------------------------------------------------- tín hiệu cổng 6
def behavior_norm(D, ref: tuple) -> float:
    """Điểm normalized trung bình của behavior policy trên episode TRAIN (chỉ để so cổng B)."""
    import numpy as np
    train = np.zeros(D.n, bool); train[D.indices["train"]] = True
    off, vals = 0, []
    for r in D.records:
        if train[off]:
            vals.append(100 * (r["return"] - ref[0]) / (ref[1] - ref[0]))
        off += r["length"]
    return float(np.mean(vals))


def signals(modes: dict, ref: tuple, beh_norm: float, plan: dict) -> dict:
    """Tính lại từ return thô: paired Δ theo seed + CI, edit/terminal rate, verdict cổng 6 (pilot)."""
    import numpy as np
    from talp10_core import boot_ci
    span = ref[1] - ref[0]
    seed_norm = {m: (100 * (np.asarray(v["returns"], float) - ref[0]) / span).mean(1) for m, v in modes.items()}
    rate = lambda m, k: float(np.asarray(modes[m][k]).sum() / (np.asarray(modes[m]["lengths"]).sum() if k == "edits"
                                                                else np.asarray(modes[m][k]).size))
    p = plan["primary"]
    out = {"seed_norm": {m: x.tolist() for m, x in seed_norm.items()},
           "behavior_norm": beh_norm, "task_norm": float(seed_norm["task"].mean()),
           "bc1_norm": float(seed_norm["bc1"].mean()) if "bc1" in seed_norm else None,
           "edit": {m: rate(m, "edits") for m in modes}, "terminal": {m: rate(m, "terminated") for m in modes},
           "pairs": {}}
    out["baseline_ok"] = out["task_norm"] >= plan["baseline_ratio"] * beh_norm
    for other in ["task"] + plan["controls"]:
        if p in seed_norm and other in seed_norm:
            d = seed_norm[p] - seed_norm[other]
            lo, hi = boot_ci(d)
            out["pairs"][other] = {"delta": float(d.mean()), "ci": [lo, hi], "seeds_better": int((d > 0).sum()),
                                   "n": len(d)}
    if p not in seed_norm:
        out["verdict"] = "NO_PRIMARY"
        return out
    pr = out["pairs"]
    out["coverage_gap"] = out["edit"][p] - out["edit"].get("random_p10", out["edit"][p])
    out["termination_delta"] = out["terminal"][p] - out["terminal"]["task"]
    if not out["baseline_ok"]:
        out["verdict"] = "BASELINE_WEAK"
    elif "random_p10" in pr and pr["random_p10"]["delta"] <= 0:
        out["verdict"] = "KILL_SIGNAL"
    elif (pr["task"]["ci"][0] > 0 and pr.get("random_p10", {"ci": [1]})["ci"][0] > 0
          and pr.get("planq_p10", {"delta": 0})["delta"] >= 0 and out["termination_delta"] <= plan["termination_tol"]):
        out["verdict"] = "GO_SIGNAL"
    else:
        out["verdict"] = "UNCLEAR"
    return out


# ----------------------------------------------------------------------------- PASTE
def paste_block(r: dict, plan: dict) -> list[str]:
    ds, ev, sg, cfg = r["dataset"], r["evaluation"], r["signals"], r["config"]
    v = r["train"]["validation"]
    m = lambda k: "—" if k not in v else " ".join("na" if x is None else f"{x:.4g}" for x in v[k])
    L = [f"===== TALP10PRO PASTE BEGIN ({ds}) =====",
         f"DS {ds} | {r['data']['dataset_id']} | {r['version']} | runner {VERSION} | sig {r['signature'][:12]} "
         f"| seeds {cfg['seeds']} | ep/seed {cfg['eval_episodes']} | reset {ev['reset_seeds'][0]}..{ev['reset_seeds'][-1]}",
         f"DATA tr_ep {len(r['split']['episodes']['train']) if 'episodes' in r['split'] else '?'} "
         f"tr {r['train']['train_transitions_per_seed'][0]} | behavior_norm {sg['behavior_norm']:.2f}",
         "TRAIN s " + " ".join(f"{k}={x:.0f}" for k, x in r["train"]["seconds"].items())
         + f" | eval s {sum(x['seconds'] for x in ev['modes'].values()):.0f} | total s {r['seconds']:.0f}",
         f"VAL task_rmse {m('task_rmse')} | world_next {m('world_next_rmse')} | fqe_bellman_raw {m('task_fqe_bellman_rmse_raw')}",
         f"VAL brier {m('termination_brier')} | brier_const {m('termination_brier_constant_train_prevalence')} "
         f"| pos {m('termination_positive_count')} | p_on_pos {m('termination_prob_on_positive')}",
         "| mode | norm | sd(seed) | CI95 | IQM | term | edit | Δ vs task | CI95 Δ | seed tốt hơn | p05 ep Δ |",
         "|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|"]
    for mode, s in ev["summary"].items():
        d = s.get("paired_delta_norm")
        L.append(f"| {mode} | {s['norm_mean']:.2f} | {s['norm_sd_seed'] or 0:.2f} | [{s['norm_ci_seed'][0]:.1f}, "
                 f"{s['norm_ci_seed'][1]:.1f}] | {s['norm_iqm_seed']:.2f} | {s['terminal_rate']:.3f} | {s['edit_rate']:.3f} | "
                 + ("— | — | — | —" if d is None else
                    f"{d:+.2f} | [{s['paired_delta_ci_seed'][0]:+.2f}, {s['paired_delta_ci_seed'][1]:+.2f}] | "
                    f"{s['seeds_improved']}/{len(cfg['seeds'])} | {s['paired_episode_delta_p05']:+.2f}") + " |")
    p = plan["primary"]
    for other, x in sg["pairs"].items():
        L.append(f"PAIR {p} - {other}: {x['delta']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] ({x['seeds_better']}/{x['n']} seed)")
    if "coverage_gap" in sg:
        L.append(f"CHECK baseline task {sg['task_norm']:.2f} vs {plan['baseline_ratio']}×behavior "
                 f"{plan['baseline_ratio'] * sg['behavior_norm']:.2f} -> {'OK' if sg['baseline_ok'] else 'YẾU'} | "
                 f"edit gap {p}-random {sg['coverage_gap']:+.3f}"
                 f"{' (KHÔNG khớp coverage)' if abs(sg['coverage_gap']) > plan['coverage_tol'] else ''} | "
                 f"Δterminal {sg['termination_delta']:+.3f}")
    L.append(f"VERDICT {sg['verdict']} (pilot exploratory trên validation panel; không phải confirmation)")
    for mode, x in sg["seed_norm"].items():
        L.append(f"SEED {mode:10s} " + " ".join(f"{v:.1f}" for v in x))
    L.append(f"===== TALP10PRO PASTE END ({ds}) =====")
    return L


def final_table(results: dict, plan: dict, names: list[str]) -> list[str]:
    done = [n for n in names if n in results]
    p = plan["primary"]
    L = ["===== TALP10PRO PASTE BEGIN (TONG KET) =====",
         f"{VERSION} | {len(done)}/{len(names)} tập xong | primary {p}",
         "| dataset | behavior | task | bc1 | " + p + " | Δ vs task [CI] | Δ vs random [CI] | Δ vs planq | edit gap | verdict |",
         "|---|---:|---:|---:|---:|---|---|---:|---:|---|"]
    def pair(sg: dict, k: str) -> str:
        if k not in sg["pairs"]:
            return "—"
        x = sg["pairs"][k]
        return f"{x['delta']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"

    for n in done:
        sg = results[n]["signals"]
        bc1 = "—" if sg["bc1_norm"] is None else f"{sg['bc1_norm']:.1f}"
        prim = "—" if p not in sg["seed_norm"] else f"{sum(sg['seed_norm'][p]) / len(sg['seed_norm'][p]):.1f}"
        L.append(f"| {n} | {sg['behavior_norm']:.1f} | {sg['task_norm']:.1f} | {bc1} | {prim} | {pair(sg, 'task')} | "
                 f"{pair(sg, 'random_p10')} | {pair(sg, 'planq_p10')} | {sg.get('coverage_gap', 0):+.3f} | {sg['verdict']} |")
    L.append("JSONL (1 dòng/tập: norm theo seed, terminal, edit):")
    for n in done:
        sg = results[n]["signals"]
        L.append(json.dumps({"ds": n, "sig": results[n]["signature"][:12], "verdict": sg["verdict"],
                             "m": {m: {"ns": [round(x, 2) for x in ns], "term": round(sg["terminal"][m], 4),
                                       "edit": round(sg["edit"][m], 4)} for m, ns in sg["seed_norm"].items()}},
                            separators=(",", ":"), ensure_ascii=False))
    L.append("===== TALP10PRO PASTE END (TONG KET) =====")
    return L


# ----------------------------------------------------------------------------- điều phối
def run_dataset(pro, name: str, cfg: dict, sig: str, root: Path, dev, out: Path, plan: dict, save: bool = True) -> dict:
    import torch
    t0 = time.time()
    log(f"{name} | nạp dữ liệu ...")
    D = pro.load_data(name, cfg, root, dev)
    beh = behavior_norm(D, D.ref)
    log(f"{name} | {D.n} transition, train {len(D.indices['train'])}, obs {D.obs_dim}, act {D.act_dim}, "
        f"T {D.t_max} | behavior norm {beh:.2f} | {time.time() - t0:.0f}s")
    m, rep = pro.train(D, cfg, dev)
    if save:
        (out / "ckpt").mkdir(parents=True, exist_ok=True)
        torch.save({"version": pro.VERSION, "model": m.state_dict(), "dataset": name, "config": cfg, "signature": sig,
                    "data": D.provenance, "smoke": False, "obs_mean": D.obs_mean, "obs_std": D.obs_std,
                    "rs": D.rs, "vs": D.vs}, out / "ckpt" / f"{name}.pt")
    ev = pro.evaluate(m, D, cfg, dev, "validation")
    r = {"version": pro.VERSION, "runner": VERSION, "config": cfg, "signature": sig, "smoke": False,
         "dataset": name, "data": D.provenance, "split": D.split, "ref": list(D.ref), "train": rep, "evaluation": ev,
         "signals": signals(ev["modes"], D.ref, beh, plan), "seconds": time.time() - t0,
         "environment": {"python": platform.python_version(), "torch": str(torch.__version__), "device": str(dev),
                         "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None}}
    del m, D
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return r


def load_previous(sig: str, names: list[str], out: Path, plan: dict) -> dict:
    found = {}
    files = list((out / "results").glob("*_validation.json"))
    for base in map(Path, plan["resume_search"]):
        if base.exists():
            files += list(base.rglob("results/*_validation.json"))
    for f in files:
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if r.get("runner") == VERSION and r.get("signature") == sig and r.get("dataset") in names and r["dataset"] not in found:
            found[r["dataset"]] = r
            log(f"resume: đã có {r['dataset']} từ {f}")
        elif r.get("dataset") and r.get("signature") != sig:
            log(f"resume: BỎ QUA {f} (signature khác)")
    return found


def preflight(pro, plan: dict, root: Path, dev, out: Path) -> None:
    """Smoke kiểm tra code/I-O trên tập đầu: 2 seed, 4 update/phase, 2 episode. Không dùng số."""
    import numpy as np
    cf = out / "preflight_config.json"
    full = plan["config"]
    cf.write_text(json.dumps({"datasets": full["datasets"][:1], "seeds": full["seeds"][:2],
                              "validation_seed0": full["validation_seed0"]}), encoding="utf-8")
    cfg = pro.configuration(cf, smoke=True)
    t0 = time.time()
    log(f"PREFLIGHT {cfg['datasets'][0]}: 2 seed, 4 update/phase, 2 episode/mode (chỉ kiểm tra code, không dùng số)")
    r = run_dataset(pro, cfg["datasets"][0], cfg, "preflight", root, dev, out, plan, save=False)
    bad = [m for m, v in r["evaluation"]["modes"].items() if not np.isfinite(np.asarray(v["returns"], float)).all()]
    if bad or set(r["evaluation"]["modes"]) != set(cfg["modes"]):
        raise RuntimeError(f"PREFLIGHT lỗi: mode không hữu hạn {bad} hoặc thiếu mode")
    paste_block(r, plan)   # kiểm tra định dạng PASTE chạy được
    log(f"PREFLIGHT OK ({time.time() - t0:.0f}s)")


def main(user_plan: dict | None = None) -> dict:
    global _LOG_FILE
    plan = copy.deepcopy(PLAN)
    env_plan = json.loads(os.environ["TALP10_PRO_PLAN"]) if os.environ.get("TALP10_PRO_PLAN") else {}
    for extra in (env_plan, user_plan or {}):
        extra = copy.deepcopy(extra)
        plan["config"].update(extra.pop("config", {}))   # override từng khóa config, không thay cả dict
        plan.update(extra)
    out = Path(plan["out_dir"]); (out / "results").mkdir(parents=True, exist_ok=True)
    _LOG_FILE = out / "run.log"
    raw("=" * 100)
    ensure_deps()
    src = locate_sources(plan)
    import torch
    import talp10_pro as pro
    torch.set_num_threads(plan["threads"] or os.cpu_count() or 4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"{VERSION} | {pro.VERSION} | src {src} | python {platform.python_version()} | torch {torch.__version__} | "
        f"device {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else " — CẢNH BÁO: KHÔNG CÓ GPU")
        + f" | cpu {os.cpu_count()}")
    cf = out / "config_used.json"
    cf.write_text(json.dumps(plan["config"], indent=1), encoding="utf-8")
    cfg = pro.configuration(cf)                          # dùng đúng kiểm tra hợp lệ của PRO
    if plan["primary"] not in cfg["modes"]:
        raise ValueError(f"primary {plan['primary']} không có trong modes")
    names = cfg["datasets"]
    root = build_data_root(plan, names, pro.core.DATASETS, out)
    log(f"data_root {root} | hash source/data để lập signature ...")
    spec = pro.provenance(cfg, root)
    sig = pro.stable_hash(spec)
    (out / "protocol.json").write_text(json.dumps({"signature": sig, "protocol": spec, "plan": plan}, indent=1), encoding="utf-8")
    log(f"signature {sig[:12]} | CFG " + json.dumps({k: cfg[k] for k in ("datasets", "seeds", "max_episodes", "batch",
        "hidden", "depth", "steps", "eval_episodes", "validation_seed0", "modes")}, separators=(",", ":")))

    results = load_previous(sig, names, out, plan)
    for n, r in results.items():
        (out / "results" / f"{n}_validation.json").write_text(json.dumps(r), encoding="utf-8")
    todo = [n for n in names if n not in results]
    log(f"Cần chạy: {todo}")
    if todo and plan["preflight"]:
        preflight(pro, plan, root, dev, out)

    budget, durations = plan["time_budget_h"] * 3600, []
    for n in todo:
        est = (max(durations) if durations else 5400.0) * (1.5 if n.startswith("ant") else 1.0)
        used = time.time() - T_START
        if used + est > budget:
            log(f"DỪNG vì ngân sách: đã dùng {used / 3600:.2f} h, ước tính {n} cần {est / 3600:.2f} h. "
                f"Lưu output (Save Version), thêm làm input phiên sau rồi chạy lại để làm tiếp.")
            break
        try:
            r = run_dataset(pro, n, cfg, sig, root, dev, out, plan)
        except Exception:
            log(f"LỖI ở {n}:\n{traceback.format_exc()}")
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        durations.append(r["seconds"])
        results[n] = r
        (out / "results" / f"{n}_validation.json").write_text(json.dumps(r), encoding="utf-8")
        for line in paste_block(r, plan):
            raw(line)
        log(f"{n} xong trong {r['seconds'] / 60:.1f} phút")

    summary = final_table(results, plan, names)
    per_ds = [line for n in names if n in results for line in paste_block(results[n], plan)]
    (out / "PASTE.txt").write_text("\n".join(summary + [""] + per_ds) + "\n", encoding="utf-8")
    for line in summary:
        raw(line)
    left = [n for n in names if n not in results]
    log(f"HẾT. Xong {len(results)}/{len(names)}. Còn lại: {left or 'không'}. File: {out / 'PASTE.txt'}, {out / 'run.log'}")
    return results


if __name__ == "__main__" and os.environ.get("TALP10_PRO_AUTORUN", "1") != "0":
    main()
