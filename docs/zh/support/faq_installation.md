<!--Metadata
title: "FAQ - 安装与依赖"
description: "安装与依赖类问题的原因与解决；不覆盖运行、硬件、精度、部署问题。"
keywords: "安装, pip, 依赖, pydantic, accelerate, 版本冲突, huggingface_hub"
-->

# 安装与依赖FAQ

> 本节覆盖msModelSlim安装与依赖相关的常见问题。新增条目按 `1.`、`2.` 顺序在文末追加，并保持“问题现象 / 问题原因 / 解决方法 / 关联文档”的四段结构（段内小节编号依次为 `x.1`~`x.4`）。

## 1. 为什么安装时提示pydantic版本冲突？

### 1.1 问题现象

安装或使用时出现类似以下报错信息：

```text
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
check-wheel-contents 0.6.0 requires pydantic~=2.0, but you have pydantic 1.0 which is incompatible.
```

### 1.2 问题原因

msModelSlim依赖pydantic>=2.10.1，当环境中已安装低版本pydantic时，会与其他依赖低版本pydantic的软件包产生版本冲突。

### 1.3 解决方法

升级pydantic至2.10.1及以上版本，或卸载环境中依赖低版本pydantic的其他软件包，直至环境无版本冲突。

### 1.4 关联文档

安装的具体步骤与依赖要求请参见《[安装指南](../install_guide/install_guide.md)》。

## 2. 为什么安装msModelSlim报错？

### 2.1 问题现象

安装时自动安装accelerate依赖库报错，出现以下两类错误信息之一：

```text
ERROR: Could not find a version that satisfies the requirement puccinialin (from versions: none)
```

或：

```text
error: subprocess-exited-with-error
```

### 2.2 问题原因

- **第一种**：部分Python 3.8环境与accelerate冲突，导致依赖解析失败。
- **第二种**：环境已升级至Python 3.9及以上后仍报错，一般是操作系统版本过低，导致安装`huggingface_hub`的子依赖失败。

### 2.3 解决方法

针对以上问题，可尝试用以下方式解决：

- 升级Python环境至Python 3.9及以上版本。
- 升级操作系统版本。
- 通过以下命令规避：

```bash
pip install "huggingface_hub==0.20.3"
pip install accelerate
```

> 注意：`huggingface_hub==0.20.3`非`accelerate`官方推荐版本，可能引发其他兼容性问题，该方案仅供参考，msModelSlim对由此带来的问题不承担相应责任。

### 2.4 关联文档

安装的具体步骤与依赖要求请参见《[安装指南](../install_guide/install_guide.md)》。

## 3. 为什么安装msModelSlim时出现SSL证书报错？

### 3.1 问题现象

安装时需要从mindstudio-pkg.obs.cn-north-4.myhuaweicloud.com下载so包，出现下述错误信息：

```text
INFO: Downloading archive SHA256 from https://mindstudio-pkg.obs.cn-north-4.myhuaweicloud.com/release/msmodelslim/prebuilt-binaries.tar.gz.sha256
ERROR: Failed to prepare prebuilt binaries: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate in certificate chain (_ssl.c:1010)>
failed to prepare prebuilt binary artifacts
```

### 3.2 问题原因

- 如果服务器需要配置代理才能连接网络，代理把OBS的证书用自己的自签根重新签发了一遍，自签发证书无法通过校验。
- 该方法需要在执行 bash install.sh 安装时关闭证书校验，存在一定安全风险；3.3 解决方法的步骤 6–8 即用于在安装完成后恢复证书校验。
- 建议优先尝试将代理根CA配置到SSL_CERT_FILE或系统证书库，如使用下述解决方法，建议先备份并检查已有文件sitecustomize.py，并安装完成后需执行 6–8 步保证安全性。

### 3.3 解决方法

针对以上问题，可先关闭证书校验，完成安装后再恢复证书校验，具体解决方式如下：

```bash
# 1. 自动定位 site-packages 目录
SITE_PKG=$(python3 -c "import site; print(site.getsitepackages()[0])")
echo "目标目录: $SITE_PKG"

# 2. 写入 sitecustomize.py（覆盖写入）
cat > "$SITE_PKG/sitecustomize.py" <<'EOF'
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
EOF

# 3. 验证文件内容
echo "--- 文件内容 ---"
cat "$SITE_PKG/sitecustomize.py"

# 4. 验证生效（应打印 unverified 相关字样，不再报证书错）
python3 -c "import ssl; print('默认context工厂:', ssl._create_default_https_context)"

# 5. 进入源码所在目录，安装msmodelslim
bash install.sh

# 6. 定位 site-packages 目录
SITE_PKG=$(python3 -c "import site; print(site.getsitepackages()[0])")

# 7. 删除刚才写入的 sitecustomize.py 文件
rm -f "$SITE_PKG/sitecustomize.py"
echo "已删除: $SITE_PKG/sitecustomize.py"

# 8. 验证是否恢复（应打印 create_default_context 相关的地址，而不是 unverified）
python3 -c "import ssl; print('当前默认context工厂:', ssl._create_default_https_context)"
```

### 3.4 关联文档

安装的具体步骤与依赖要求请参见《[安装指南](../install_guide/install_guide.md)》。
