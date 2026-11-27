"""生成 SadTalker Colab 一键出片笔记本（上传照片+音频 -> 说话视频）。"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


cells = [
    md("""# SadTalker 一键出片：照片 + 音频 → 说话视频

小组作业用：上传一张**正脸/上半身照片** + 一段**录音**，生成"本人在说话"的视频。

## 使用步骤（照着做就行）
1. 顶部菜单 **编辑 → 笔记本设置 → 硬件加速器** 选 **T4 GPU**（免费）。
2. 从第一个代码格开始，依次点每格左边的 **▶** 运行。
3. 第 3 格会弹出上传按钮：传 **1 张照片** + **1 段音频**。
4. 最后一格出视频并自动下载；也可在视频上右键另存。

> 全程约 10–20 分钟。免费 Colab 有时长上限，一次跑完足够。
> 照片建议：光线好、正脸、无遮挡、上半身效果最像"真人出镜"。"""),

    code("""import torch, sys
print("Python", sys.version.split()[0], "| Torch", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "未检测到")
assert torch.cuda.is_available(), "请先：编辑 -> 笔记本设置 -> 硬件加速器 -> T4 GPU，再重跑本格"
"""),

    md("## 1. 上传你的照片和音频"),
    code("""from google.colab import files
import os, glob
print("请上传：1 张照片(jpg/png) + 1 段音频(wav/mp3/m4a)")
uploaded = files.upload()
photos = [f for f in uploaded if f.lower().endswith(('.jpg','.jpeg','.png'))]
audios = [f for f in uploaded if f.lower().endswith(('.wav','.mp3','.m4a','.ogg','.flac'))]
assert photos, "没找到照片，请传 jpg/png"
assert audios, "没找到音频，请传 wav/mp3/m4a"
PHOTO = '/content/' + photos[0]
AUDIO_SRC = '/content/' + audios[0]
print("照片:", PHOTO, "| 音频:", AUDIO_SRC)
"""),

    code("""import subprocess
AUDIO = '/content/driven.wav'
subprocess.run(['ffmpeg','-y','-i',AUDIO_SRC,'-ar','16000','-ac','1',AUDIO],
               check=True, capture_output=True)
print("音频已标准化为 wav:", AUDIO)
"""),

    md("## 2. 安装环境与下载模型（约 5–10 分钟）"),
    code("""!git clone -q https://github.com/OpenTalker/SadTalker.git /content/SadTalker
%cd /content/SadTalker
# 不锁死版本：Colab Python 3.13 装不上 numpy<2 等老版本，锁了会导致整条 pip 失败、依赖全缺。
# 兼容问题在生成那格用源码补丁统一处理。
!pip install -q face_alignment imageio imageio-ffmpeg librosa numba resampy pydub kornia yacs pyyaml joblib scikit-image basicsr facexlib gfpgan safetensors av gradio
!apt-get -qq install ffmpeg
import torch
print("安装完成 | CUDA 可用:", torch.cuda.is_available())
"""),

    code("""!bash scripts/download_models.sh
print("模型下载完成")
"""),

    md("""## 3. 生成视频

默认按"上半身照片"处理，效果最接近真人出镜。
如果你传的是**只有脸的大头特写**，把下面 `PREPROCESS` 改成 `"crop"` 再运行。"""),
    code("""import subprocess, os, glob, re, sys

# 兜底补装 kornia 等依赖（旧版笔记本若装依赖失败会缺这些）
try:
    import kornia
except ImportError:
    print("补装 kornia 等依赖中…")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "kornia", "face_alignment", "basicsr", "facexlib",
                    "gfpgan", "safetensors", "av", "imageio-ffmpeg"], check=False)

# 修复 numpy 2.x 兼容：Colab Python 3.13 装不了 numpy<2，
# 而 SadTalker 老代码用了 numpy 2 已删除的 np.VisibleDeprecationWarning / np.float 等。
SRC_ROOT = "/content/SadTalker"
for fp in glob.glob(SRC_ROOT + "/**/*.py", recursive=True):
    try:
        with open(fp, encoding="utf-8") as f:
            s = f.read()
    except Exception:
        continue
    orig = s
    s = re.sub(r'np\\.VisibleDeprecationWarning\\b', 'UserWarning', s)
    s = re.sub(r'np\\.float_\\b', 'np.float64', s)
    s = re.sub(r'np\\.complex_\\b', 'np.complex128', s)
    for old, new in [('float','float'), ('int','int'), ('bool','bool'),
                     ('object','object'), ('complex','complex'), ('str','str'), ('long','int')]:
        s = re.sub(r'np\\.' + old + r'\\b', new, s)
    if s != orig:
        with open(fp, "w", encoding="utf-8") as f:
            f.write(s)

PREPROCESS = "full"   # 上半身/全身照用 full；只有大脸特写改成 crop
EXTRA = ["--still"] if PREPROCESS == "full" else []
os.makedirs('/content/results', exist_ok=True)
# 用参数列表传参（不用 shell），文件名带空格/括号也不会报错
cmd = ["python", SRC_ROOT + "/inference.py",
       "--driven_audio", AUDIO,
       "--source_image", PHOTO,
       "--result_dir", "/content/results",
       "--preprocess", PREPROCESS,
       *EXTRA,
       "--enhancer", "gfpgan"]
print("运行:", " ".join(cmd))
r = subprocess.run(cmd, cwd=SRC_ROOT, capture_output=True, text=True)
print(r.stdout[-1500:])
if r.returncode != 0:
    print("出错信息：", r.stderr[-2500:])
else:
    print("生成成功！")
"""),

    md("## 4. 预览并下载"),
    code("""from IPython.display import HTML, display
from base64 import b64encode
vids = glob.glob('/content/results/**/*.mp4', recursive=True)
assert vids, "没找到视频，请看上一格的出错信息并把报错发我"
mp4 = max(vids, key=os.path.getmtime)
print("视频文件:", mp4)
data = "data:video/mp4;base64," + b64encode(open(mp4, 'rb').read()).decode()
display(HTML(f'<video width="480" controls><source src="{data}" type="video/mp4"></video>'))
files.download(mp4)
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuClass": "standard"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = os.path.join(HERE, "sadtalker_upload.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("saved", out, "cells:", len(cells))
