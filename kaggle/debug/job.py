import os
for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
    depth = root.count("/") - 2
    if depth <= 4:
        print(root, "dirs:", sorted(dirs)[:5], "files:", sorted(files)[:5], flush=True)
    if depth >= 4:
        dirs[:] = []
print("islink /kaggle/input:", os.path.islink("/kaggle/input"))
for e in os.scandir("/kaggle/input"):
    print(e.path, e.is_symlink(), os.path.realpath(e.path))
