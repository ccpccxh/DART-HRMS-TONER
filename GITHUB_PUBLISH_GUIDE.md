# GitHub发布指南

## 📋 发布前准备清单

### ✅ 已完成的准备工作

1. ✅ 代码整理完成 (16个脚本)
2. ✅ 路径标准化 (使用相对路径)
3. ✅ 图表文本英文化
4. ✅ 验证报告生成
5. ✅ README.md 创建
6. ✅ LICENSE 文件创建
7. ✅ .gitignore 配置
8. ✅ 文档完整 (QUICKSTART, PROJECT_STRUCTURE_AND_USAGE)

---

## 🚀 发布步骤

### 步骤1: 初始化Git仓库

```bash
cd /Users/chenxh/kiro/analytical_chemistry/toner-dart-ms-github

# 初始化仓库
git init

# 配置用户信息（如果还没配置）
git config user.name "Your Name"
git config user.email "your.email@example.com"
```

### 步骤2: 添加文件到Git

```bash
# 添加所有源代码和文档
git add src/
git add paper_figures/
git add README.md
git add LICENSE
git add .gitignore
git add QUICKSTART.md
git add PROJECT_STRUCTURE_AND_USAGE.md
git add FINAL_VALIDATION_SUMMARY.txt
git add COMPLETE_VALIDATION_REPORT.md

# 创建results目录结构（但不添加大文件）
mkdir -p results/figures results/tables
touch results/figures/.gitkeep
touch results/tables/.gitkeep
git add results/

# 检查将要提交的文件
git status
```

### 步骤3: 首次提交

```bash
git commit -m "Initial commit: Complete reproducible code for toner classification

- Add 16 Python scripts for full pipeline
- Include documentation (README, QUICKSTART, detailed usage guide)
- Add validation reports showing 89.39% accuracy
- All figure texts in English
- Reproducibility score: 5/5 stars"
```

### 步骤4: 在GitHub上创建仓库

1. 访问 https://github.com/new
2. 填写仓库信息：
   - **Repository name**: `toner-dart-ms-classification` (或您喜欢的名称)
   - **Description**: "Reproducible code for toner classification using DART-MS with hybrid prototypical-siamese network"
   - **Public** or **Private**: 根据需要选择
   - **不要**勾选 "Initialize with README" (我们已经有了)
3. 点击 "Create repository"

### 步骤5: 连接到远程仓库并推送

```bash
# 添加远程仓库 (替换YOUR_USERNAME和YOUR_REPO为实际值)
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git

# 推送到GitHub
git branch -M main
git push -u origin main
```

---

## 📦 关于大数据文件

由于GitHub限制单个文件不能超过100MB，数据文件需要另外处理：

### 选项1: 使用Git LFS (推荐)

```bash
# 安装Git LFS
brew install git-lfs  # macOS
# 或 apt-get install git-lfs  # Linux

# 初始化Git LFS
git lfs install

# 追踪大文件
git lfs track "*.joblib"
git lfs track "*.pkl"
git add .gitattributes
git commit -m "Add Git LFS for large data files"

# 然后可以添加数据文件
git add github_final/
git commit -m "Add data files via Git LFS"
git push
```

### 选项2: 提供下载链接

在README.md中说明数据文件托管在：
- Google Drive
- Zenodo
- Figshare
- 您的机构服务器

### 选项3: 只提交代码

保持当前的.gitignore配置，不提交数据文件，在README中说明：
- 数据可应要求提供
- 联系方式：your.email@example.com

---

## 📝 发布后的检查清单

### 在GitHub网页上检查：

- [ ] README.md 显示正常
- [ ] 代码结构清晰
- [ ] LICENSE 文件存在
- [ ] 所有链接可用
- [ ] 文档完整

### 测试可复现性：

```bash
# 在新位置克隆仓库
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO

# 创建数据符号链接
ln -s /path/to/data github_final

# 运行核心验证
cd src/models
python3 final_hybrid_prototypical_siamese_5fold.py
```

---

## 🎯 建议的GitHub仓库设置

### Topics (标签)

添加以下topics使仓库更容易被发现：
- `mass-spectrometry`
- `dart-ms`
- `deep-learning`
- `prototypical-networks`
- `siamese-network`
- `toner-classification`
- `reproducible-research`

### About描述

```
Reproducible code for toner classification using DART-MS and hybrid prototypical-siamese network. Achieves 89.39% accuracy with complete documentation.
```

### README badges

已包含在README.md中：
- License badge
- Python version badge
- Code style badge

---

## 📢 发布宣传

发布后可以：

1. **在论文中引用**: 提供GitHub链接
2. **社交媒体**: Twitter, LinkedIn分享
3. **学术平台**: ResearchGate, Academia.edu
4. **论坛讨论**: Reddit (r/MachineLearning), 专业论坛

---

## 🔄 后续更新

```bash
# 修改代码后
git add .
git commit -m "描述你的修改"
git push

# 创建版本标签
git tag -a v1.0.0 -m "First stable release"
git push origin v1.0.0
```

---

## ⚠️ 注意事项

1. **不要提交敏感信息**: 检查没有包含密码、API密钥等
2. **检查文件大小**: 确保没有超过100MB的文件（除非使用Git LFS）
3. **测试克隆**: 在发布前，在另一个位置测试克隆和运行
4. **文档更新**: 确保README中的信息是最新的

---

## ✅ 当前状态

- [x] 代码整理完成
- [x] 文档齐全
- [x] 验证通过
- [x] README创建
- [x] LICENSE添加
- [ ] Git初始化 ← **下一步**
- [ ] 推送到GitHub
- [ ] 发布宣传

---

**准备完成！按照上述步骤即可发布到GitHub。**

如有问题，请参考：
- GitHub官方文档: https://docs.github.com/
- Git教程: https://git-scm.com/doc
