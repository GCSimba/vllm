"""Copy compiled artifacts from the installed vLLM wheel into this checkout.

Files that exist only in the wheel (extensions, bundled libs, `_version.py`)
are copied next to the checkout's Python sources, so that importing `vllm`
from the checkout runs this branch's Python code on the wheel's kernels.
"""

import importlib.util
import os
import shutil

site_dir = importlib.util.find_spec("vllm").submodule_search_locations[0]
repo_dir = os.path.join(os.environ.get("GITHUB_WORKSPACE", os.getcwd()), "vllm")
copied = 0
for root, _, files in os.walk(site_dir):
    for name in files:
        if name.endswith((".py", ".pyc")) and name != "_version.py":
            continue
        src = os.path.join(root, name)
        rel = os.path.relpath(src, site_dir)
        dst = os.path.join(repo_dir, rel)
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
        if copied <= 60:
            print("overlay:", rel)
print(f"overlay: copied {copied} files from {site_dir} to {repo_dir}")
