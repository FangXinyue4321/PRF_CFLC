# NLP experiment environment

Collected on 2026-12-22. Experiment hardware: one NVIDIA GeForce RTX 4090D per server (confirmed by the experimenter). The report was collected without a GPU attached, so GPU detection was unavailable. Local machine identifiers and build paths are omitted. The inventory describes the current environment; it is not an installation lockfile.

```text
========== SYSTEM ==========
Tue Dec 22 15:26:30 CST 2026
Linux [container name omitted] 5.15.0-101-generic #111-Ubuntu SMP Tue Mar 5 20:16:58 UTC 2024 x86_64 x86_64 x86_64 GNU/Linux
PRETTY_NAME="Ubuntu 22.04.3 LTS"
NAME="Ubuntu"
VERSION_ID="22.04"
VERSION="22.04.3 LTS (Jammy Jellyfish)"
VERSION_CODENAME=jammy
ID=ubuntu
ID_LIKE=debian
HOME_URL="https://www.ubuntu.com/"
SUPPORT_URL="https://help.ubuntu.com/"
BUG_REPORT_URL="https://bugs.launchpad.net/ubuntu/"
PRIVACY_POLICY_URL="https://www.ubuntu.com/legal/terms-and-policies/privacy-policy"
UBUNTU_CODENAME=jammy

========== PYTHON ==========
Python executable: preinstalled Miniconda Python (base installation)
Python 3.10.8
pip 22.3.1 (Python 3.10)

========== KEY PACKAGES ==========
Python: 3.10.8 (main, Nov 24 2022, 14:13:03) [GCC 11.2.0]
Platform: Linux-5.15.0-101-generic-x86_64-with-glibc2.35
torch: 2.1.2+cu121
torchvision: 0.16.2+cu121
torchaudio: NOT INSTALLED
numpy: 1.26.3
scipy: 1.15.3
pandas: 2.3.3
scikit-learn: 1.7.2
timm: 1.0.27
transformers: 4.46.3
datasets: 2.21.0
tokenizers: 0.20.3
accelerate: 1.0.1
textattack: 0.3.11
nltk: 3.10.3
sentencepiece: 0.2.2
matplotlib: 3.8.2
Pillow: 10.2.0
openpyxl: 3.1.5
Torch CUDA version: 12.1
CUDA available: False
cuDNN version: 8902

========== ALL INSTALLED PACKAGES ==========
absl-py==2.0.0
accelerate==1.0.1
aiohappyeyeballs==2.7.1
aiohttp==3.14.3
aiosignal==1.4.0
annotated-doc==0.0.4
anyio==4.2.0
anytree==2.13.0
argon2-cffi==23.1.0
argon2-cffi-bindings==21.2.0
arrow==1.3.0
asttokens==2.4.1
astunparse==1.6.3
async-lru==2.0.4
async-timeout==5.0.1
attrs==23.2.0
Babel==2.14.0
beautifulsoup4==4.12.2
bert-score==0.3.13
bioc==2.1
bleach==6.1.0
boto3==1.43.93
botocore==1.43.93
brotlipy==0.7.0
cachetools==5.3.2
certifi==2026.7.22
cffi [local build; exact version not reported by pip freeze]
charset-normalizer [local build; exact version not reported by pip freeze]
click==8.5.0
comm==0.2.1
conda==22.11.1
conda-content-trust [local build; exact version not reported by pip freeze]
conda-package-handling [local build; exact version not reported by pip freeze]
conllu==4.5.3
contourpy==1.2.0
cryptography [local build; exact version not reported by pip freeze]
cycler==0.12.1
datasets==2.21.0
debugpy==1.8.0
decorator==5.1.1
defusedxml==0.7.1
Deprecated==1.3.1
dill==0.3.8
docopt==0.6.2
editdistance==0.8.1
et_xmlfile==2.0.0
exceptiongroup==1.2.0
executing==2.0.1
fastjsonschema==2.19.1
filelock==3.13.1
flair==0.15.1
flatbuffers==25.12.19
fonttools==4.47.0
fqdn==1.5.1
frozenlist==1.8.0
fsspec==2023.12.2
ftfy==6.3.1
gast==0.7.0
gdown==6.2.0
google-auth==2.26.1
google-auth-oauthlib==1.2.0
google-pasta==0.2.0
grpcio==1.60.0
h11==0.16.0
h5py==3.16.0
hf-xet==1.5.1
httpcore==1.0.9
httpx==0.28.1
huggingface_hub==0.36.2
idna [local build; exact version not reported by pip freeze]
intervaltree==3.2.1
ipykernel==6.28.0
ipython==8.20.0
ipywidgets==8.1.1
isoduration==20.11.0
jedi==0.19.1
jieba==0.42.1
Jinja2==3.1.2
jmespath==1.1.0
joblib==1.5.3
json5==0.9.14
jsonlines==4.0.0
jsonpointer==2.4
jsonschema==4.20.0
jsonschema-specifications==2023.12.1
jupyter-events==0.9.0
jupyter-lsp==2.2.1
jupyter_client==8.6.0
jupyter_core==5.7.1
jupyter_server==2.12.2
jupyter_server_terminals==0.5.1
jupyterlab==4.0.10
jupyterlab-language-pack-zh-CN==4.0.post6
jupyterlab-widgets==3.0.9
jupyterlab_pygments==0.3.0
jupyterlab_server==2.25.2
keras==2.15.0
kiwisolver==1.4.5
langdetect==1.0.9
language_tool_python==3.4.0
lemminflect==0.2.3
Levenshtein==0.27.4
libclang==18.1.1
lru-dict==1.4.1
lxml==6.1.3
Markdown==3.5.1
markdown-it-py==4.2.0
MarkupSafe==2.1.3
matplotlib==3.8.2
matplotlib-inline==0.1.6
mdurl==0.1.2
mistune==3.0.2
ml-dtypes==0.2.0
more-itertools==11.1.0
mpld3==0.5.12
mpmath==1.3.0
multidict==6.7.1
multiprocess==0.70.16
nbclient==0.9.0
nbconvert==7.14.0
nbformat==5.9.2
nest-asyncio==1.5.8
networkx==3.2.1
nltk==3.10.3
notebook_shim==0.2.3
num2words==0.5.14
numpy==1.26.3
oauthlib==3.2.2
OpenHowNet==2.0
openpyxl==3.1.5
opt_einsum==3.4.0
overrides==7.4.0
packaging==23.2
pandas==2.3.3
pandocfilters==1.5.0
parso==0.8.3
pexpect==4.9.0
pillow==10.2.0
pinyin==0.4.0
platformdirs==4.1.0
pluggy [local build; exact version not reported by pip freeze]
pptree==3.1
prometheus-client==0.19.0
prompt-toolkit==3.0.43
propcache==0.5.2
protobuf==4.23.4
psutil==5.9.7
ptyprocess==0.7.0
pure-eval==0.2.2
pyarrow==25.0.1
pyasn1==0.5.1
pyasn1-modules==0.3.0
pycosat [local build; exact version not reported by pip freeze]
pycparser [local build; exact version not reported by pip freeze]
Pygments==2.17.2
pyOpenSSL [local build; exact version not reported by pip freeze]
pyparsing==3.1.1
PySocks [local build; exact version not reported by pip freeze]
python-dateutil==2.8.2
python-json-logger==2.0.7
pytorch_revgrad==0.2.0
pytz==2026.2
PyYAML==6.0.1
pyzmq==25.1.2
RapidFuzz==3.14.5
referencing==0.32.1
regex==2026.9.3
requests==2.34.2
requests-oauthlib==1.3.1
rfc3339-validator==0.1.4
rfc3986-validator==0.1.1
rich==15.0.0
rpds-py==0.16.2
rsa==4.9
ruamel.yaml [local build; exact version not reported by pip freeze]
ruamel.yaml.clib [local build; exact version not reported by pip freeze]
s3transfer==0.19.2
safetensors==0.8.0
scikit-learn==1.7.2
scipy==1.15.3
seaborn==0.13.2
segtok==1.5.11
Send2Trash==1.8.2
sentencepiece==0.2.2
shellingham==1.5.4
six [local build; exact version not reported by pip freeze]
sniffio==1.3.0
sortedcontainers==2.4.0
soupsieve==2.5
sqlitedict==2.1.0
stack-data==0.6.3
supervisor==4.2.5
sympy==1.12
tabulate==0.10.0
tenacity==9.1.4
tensorboard==2.15.1
tensorboard-data-server==0.7.2
tensorflow==2.15.0
tensorflow-estimator==2.15.0
tensorflow-io-gcs-filesystem==0.37.1
termcolor==3.3.0
terminado==0.18.0
terminaltables==3.1.10
textattack==0.3.11
threadpoolctl==3.6.0
timm==1.0.27
tinycss2==1.2.1
tokenizers==0.20.3
toml==0.10.2
tomli==2.0.1
toolz [local build; exact version not reported by pip freeze]
torch==2.1.2+cu121
torchvision==0.16.2+cu121
tornado==6.4
tqdm==4.70.0
traitlets==5.14.1
transformer-smaller-training-vocab==0.4.2
transformers==4.46.3
triton==2.1.0
typer==0.25.1
types-python-dateutil==2.8.19.20240106
typing_extensions==4.9.0
tzdata==2026.2
uri-template==1.3.0
urllib3 [local build; exact version not reported by pip freeze]
wcwidth==0.2.13
webcolors==1.13
webencodings==0.5.1
websocket-client==1.7.0
Werkzeug==3.0.1
widgetsnbextension==4.0.9
Wikipedia-API==0.16.0
word2number==1.1
wrapt==1.14.2
xlsxwriter==3.2.9
xxhash==4.0.1
yarl==1.24.5

========== NVIDIA GPU ==========
```
