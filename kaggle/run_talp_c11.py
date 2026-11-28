"""Khởi chạy TALP-C11 từ checkout GitHub trong Kaggle Notebook."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('smoke', 'pilot', 'full'), default='smoke')
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    parser.add_argument('--data-root', type=Path, help='Thư mục corpus Minari hoặc file ZIP')
    parser.add_argument('--out-dir', type=Path, help='Thư mục ghi kết quả và checkpoint')
    parser.add_argument('--datasets', nargs='+', help='Tên dataset rút gọn, ví dụ hopper-medium')
    args = parser.parse_args()

    kaggle_working = Path('/kaggle/working')
    if kaggle_working.is_dir():
        default_output = kaggle_working / f'talp_c11_v6_{args.profile}'
    else:
        default_output = Path('talp_c11_v6_out') / args.profile

    settings = {
        'profile': args.profile,
        'device': args.device,
        'out_dir': str(args.out_dir or default_output),
    }
    if args.data_root is not None:
        if not args.data_root.exists():
            parser.error(f'Không tìm thấy dữ liệu tại {args.data_root}')
        settings['data_root'] = str(args.data_root.resolve())
    if args.datasets:
        settings['datasets'] = args.datasets

    runner = Path(__file__).resolve().parents[1] / 'talp_mujoco/code/talp_c11_kaggle.py'
    env = {**os.environ, 'TALP_C11_CFG': json.dumps(settings), 'TALP_C11_AUTORUN': '1'}
    return subprocess.run([sys.executable, '-X', 'utf8', '-u', str(runner)], env=env).returncode


if __name__ == '__main__':
    raise SystemExit(main())
