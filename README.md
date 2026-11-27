# SadTalker Colab 一键出片

一张照片 + 一段音频 → 生成"本人在说话"的视频。用于小组作业录播，不用真人重新录。

## 直接用（Colab）

点这个链接在 Colab 打开本笔记本：

**https://colab.research.google.com/github/wuxuanren2008-ux/sadtalker-colab/blob/main/sadtalker_upload.ipynb**

## 步骤

1. 用谷歌账号登录 Colab。
2. 菜单 **编辑 → 笔记本设置 → 硬件加速器** 选 **T4 GPU**（免费）。
3. 从上往下依次运行每个代码格（点左边的 ▶）。
4. 第 3 格上传 **1 张正脸/上半身照片** + **1 段音频**（wav/mp3/m4a）。
5. 最后一格出视频并自动下载。

全程 10–20 分钟。照片建议光线好、正脸、无遮挡，上半身效果最像真人出镜。
如果传的是大脸特写，把第 3 格（生成视频那格）的 `PREPROCESS = "full"` 改成 `"crop"`。

## 这个笔记本改了什么

官方 Colab 用的是 Python 3.8 + torch 1.12 + cu113，在现在的 Colab 环境装不上。
本笔记本：用 Colab 自带新 torch，去掉过时的固定版本（只保留 numpy<2 防旧代码报错），并加入上传自己的照片/音频、音频统一转 wav、生成后预览下载。

## 出处

- 模型：SadTalker (CVPR 2023), https://github.com/OpenTalker/SadTalker , Apache 2.0
- 注意事项：请只用自己的照片和音频，用于正当作业用途。
