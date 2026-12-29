# 免费云端部署指南（Streamlit Community Cloud · 关电脑也能手机随时看）

本项目已配齐 **登录密码锁**、**云端持仓防丢失（Secrets 自动恢复 + JSON 备份）** 与 `.gitignore` 安全隔离规则。按以下 **4 步（约 3 分钟）** 即可 0 元部署到云端，获得专属 HTTPS 手机访问网址：

---

## 第 1 步：把 `D:\AI\A` 上传到 GitHub **私有仓库（Private）**

1. 登录 [GitHub](https://github.com) → 点击右上角 `+` → `New repository`。
2. 仓库名填例如 `a-share-radar`，**务必勾选 `Private`（私有仓库）**，点击 `Create repository`。
3. 在电脑上打开 PowerShell，执行以下命令把代码推送上去（`.gitignore` 会自动排除 `.venv/`、`cache/*.db` 和本地 `secrets.toml`，绝不会泄露你的密码和本地数据库）：

```powershell
cd D:\AI\A
git init
git add .
git commit -m "init a-share radar cloud-ready"
git branch -M main
git remote add origin https://github.com/<你的GitHub用户名>/a-share-radar.git
git push -u origin main
```

---

## 第 2 步：在 Streamlit Community Cloud 一键免费部署

1. 打开 [https://share.streamlit.io](https://share.streamlit.io)，用你的 GitHub 账号登录并授权。
2. 点击 **`Create app`** → 选择 **`Deploy a public app from GitHub`**（注：Streamlit 免费版支持部署 GitHub **Private 私有仓库**，点击选择你的 `a-share-radar` 即可）。
3. 确认以下 3 项配置：
   - **Repository**：`<你的GitHub用户名>/a-share-radar`
   - **Branch**：`main`
   - **Main file path**：`app.py`
4. 点击下方 **`Advanced settings`**，打开 **Secrets** 文本框，粘贴下面内容（**把密码改成你自己的强密码**）：

```toml
APP_PASSWORD = "你自己的强密码_例如Stock2026!"
```

5. 点击 **`Deploy!`**，等待 1~2 分钟依赖安装完成，就会生成一个类似 `https://你的应用名.streamlit.app` 的 **HTTPS 加密网址**！

---

## 第 3 步：首次打开同步数据 & 手机添加到桌面

1. 手机浏览器直接打开 `https://你的应用名.streamlit.app`，输入你刚才设置的 `APP_PASSWORD` 登录。
2. 首次启动云端缓存为空，点左侧边栏 **「🔄 一键同步真实数据」**（约 30~40 秒完成首次拉取）。
3. **手机端像 App 一样使用**：
   - 苹果 iPhone（Safari）：点底部分享按钮 → **「添加到主屏幕」**；
   - 安卓手机（Chrome/自带浏览器）：点菜单 → **「添加到主屏幕」**。

---

## 第 4 步：防止免费云端重启后持仓丢失（1 分钟永久防丢）

Streamlit 免费云端如果几天没人访问会休眠，重新唤醒时会重置本地临时盘。我们已经为你内置了零成本永久防丢方案：
1. 在第 4 页 **「持仓管理与标的体检」** 录入你所有真实的持仓成本和股数。
2. 展开 **「☁️ 云端持仓防丢失」**，复制自动生成的那一行 `PORTFOLIO_JSON = '''[...]'''`。
3. 回到 Streamlit Cloud 后台 → 点右下角 **`Manage app` → `Settings` → `Secrets`**，把这一行粘贴在 `APP_PASSWORD` 下方并点 `Save`！
4. 从此哪怕云端重启 100 次，每次唤醒都会**自动瞬间恢复你的全部真实持仓和成本价**！

---

## 安全提醒
- 平台**不接任何券商交易接口，不存任何交易密码或资金账号**，无资金安全风险。
- 只要设好 `APP_PASSWORD` 且 GitHub 仓库保持 `Private`，外人既看不到代码，也进不去页面。
- 如果日后发现在海外免费云端拉取国内 A 股接口偶尔较慢，也可以把同一份代码无缝搬到国内轻量云服务器（30~60元/年）。
