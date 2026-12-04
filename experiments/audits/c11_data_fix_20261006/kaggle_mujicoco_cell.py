# Chạy cell này trong cùng kernel sau cell chứa toàn bộ C11 v6.
# FileNotFoundError ở discovery vẫn để các hàm, gồm main, được định nghĩa.
# Giữ nguyên profile/seed/model hiện tại; chỉ đổi đường dẫn dữ liệu và output.
main({
    "data_root": "/kaggle/input/datasets/duong125/mujicoco/minari_mujoco10",
    "out_dir": "/kaggle/working/talp_c11_v6_mujicoco",
})
