# Auto_prd_test_expert 运行前置条件检查

检查日期：2026-08-04  
本次操作范围：迁移到豆包 / 火山方舟后的运行条件说明；未在本文档更新过程中启动应用。

## 项目入口

项目是一个 Python 3.10 + Streamlit + 豆包 / 火山方舟 Ark API + ChromaDB 的本地 Web 应用。

主要入口：

```bash
streamlit run ui/main.py
```

Docker 入口：

```bash
docker compose up -d --build
```

启动后默认访问：

```text
http://127.0.0.1:8501
```

## 必要运行条件

### 1. 火山方舟 / 豆包配置

应用依赖火山方舟 / 豆包 API：

- 文本生成：豆包文本模型或 Endpoint
- 图片/UI 图解析：豆包视觉模型或 Endpoint
- 向量嵌入：豆包向量/Embedding 模型或 Endpoint
- PDF：默认本地抽取文字；扫描件 PDF 需要后续 OCR/视觉增强

配置方式二选一：

1. 复制 `data/user_config.example.json` 为 `data/user_config.json`，填入：

   ```json
   {
     "provider": "doubao",
     "ark_api_key": "YOUR_VOLCENGINE_ARK_API_KEY_HERE",
     "ark_base_url": "https://ark.cn-beijing.volces.com/api/v3",
     "doubao_chat_model": "doubao-seed-2-1-turbo-260628",
     "doubao_vision_model": "doubao-seed-2-1-pro-260628",
     "doubao_embedding_model": "doubao-embedding-vision-251215"
   }
   ```

2. 或设置环境变量：

   ```powershell
   $env:ARK_API_KEY="YOUR_VOLCENGINE_ARK_API_KEY_HERE"
   $env:ARK_BASE_URL="https://ark.cn-beijing.volces.com/api/v3"
   $env:DOUBAO_CHAT_MODEL="doubao-seed-2-1-turbo-260628"
   $env:DOUBAO_VISION_MODEL="doubao-seed-2-1-pro-260628"
   $env:DOUBAO_EMBEDDING_MODEL="doubao-embedding-vision-251215"
   ```

注意：`data/user_config.json` 已在 `.gitignore` 中忽略，不应提交。

Embedding 模型迁移说明：`doubao-embedding-large-text-240915` 和 `doubao-embedding-large-text-250515`
属于旧版本，推荐迁移到 `doubao-embedding-vision-251215`。迁移后需要重建本地知识库向量数据，
避免新旧 embedding 混用导致检索结果异常；本项目的向量数据默认保存在 `data/vector_db_doubao_vision`。

### 2. 网络访问

豆包 / 火山方舟属于国内服务，默认不再注入本地代理。项目会尊重系统已有的 `HTTP_PROXY` / `HTTPS_PROXY`，但不会自动设置 `127.0.0.1:7897`。

### 3. Python 本地运行条件

推荐按 README 使用 Conda 创建 Python 3.10 环境：

```bash
conda create -n doubao_test python=3.10
conda activate doubao_test
pip install -r requirements.txt
streamlit run ui/main.py
```

依赖版本来自 `requirements.txt`：

```text
chromadb==1.3.5
httpx==0.27.0
openai==2.11.0
pandas==2.3.3
pillow==12.0.0
PyYAML==6.0.3
streamlit==1.51.0
watchdog==6.0.0
pypdf==6.4.1
pytest==9.0.2
```

### 4. Docker 运行条件

Docker 方式需要：

- Docker Desktop 已安装并启动；
- Docker daemon 可连接；
- `docker compose` 可用；
- 8501 端口未被占用；
- 火山方舟 API Key、Base URL 和模型/Endpoint 已配置。

Docker Compose 会挂载：

```text
./data:/app/data
```

因此向量库、上传文件和本地配置会持久化到仓库的 `data/` 目录。

## 本机历史检查结果

当前仓库路径：

```text
D:\bytedance\ByteDance--Auto_prd_test_agent
```

历史检查结果：

| 项目 | 检查结果 |
| --- | --- |
| Git | `git version 2.45.1.windows.1` |
| Python 默认版本 | `Python 3.12.7` |
| Pip | `pip 24.2`，位于 `F:\Anaconda` |
| Conda | `conda 24.11.3` |
| Conda 环境 | `base`、`py39env` |
| Python 3.10 环境 | 未发现现成环境 |
| Docker CLI | `Docker version 29.3.1` |
| Docker Compose | `Docker Compose version v5.1.0` |
| Docker daemon | 当时未连接，Docker Desktop/daemon 未启动 |
| 8501 端口 | 当时可用 |
| `data/user_config.json` | 当时不存在 |
| `data/user_config.example.json` | 存在 |

## 当前缺口

在真正运行前，本机还需要补齐：

1. 准备火山方舟 API Key、Base URL、文本模型、视觉模型和向量模型/Endpoint。
2. 如果走本地源码方式，建议新建 Python 3.10 Conda 环境；当前默认 Python 是 3.12，不建议直接用它跑生产依赖。
3. 如果走 Docker 方式，需要先启动 Docker Desktop/daemon。
4. 如果要使用图片/UI 图解析，需要确认所选豆包视觉模型支持图片理解。
5. 如果上传扫描件 PDF，需要额外 OCR 或后续视觉增强；当前只默认抽取普通 PDF 文本。

## 未执行事项

本文档更新过程中没有执行：

- `pip install -r requirements.txt`
- `docker compose up -d --build`
- `streamlit run ui/main.py`
- 任何真实火山方舟 / 豆包 API 业务调用
