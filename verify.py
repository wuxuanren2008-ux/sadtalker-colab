import json
d = json.load(open('sadtalker_upload.ipynb', encoding='utf-8'))
all_src = "\n".join("".join(c['source']) for c in d['cells'])
print("cells:", len(d['cells']))
print("shell=True present:", "shell=True" in all_src)
print("numpy compat patch present:", "VisibleDeprecationWarning" in all_src)
print("list-arg form present:", '"--driven_audio", AUDIO' in all_src)
