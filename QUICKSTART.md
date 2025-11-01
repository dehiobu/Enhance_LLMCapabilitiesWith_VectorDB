# 🚀 Quick Start Guide

Get your Library RAG Solution up and running in 30 minutes!

## Prerequisites

- AWS Account with admin access
- AWS CLI installed and configured
- Python 3.8+ installed
- 30 minutes of time
- ~$5-10 for testing (remember to cleanup!)

## Step-by-Step Setup

### 1️⃣ Clone and Setup (2 minutes)

```bash
# Clone the repository
git clone https://github.com/your-repo/library-rag-solution.git
cd library-rag-solution

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Mac/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2️⃣ Configure AWS (1 minute)

```bash
# Configure AWS credentials
aws configure
# Enter your:
# - AWS Access Key ID
# - AWS Secret Access Key
# - Default region (e.g., us-east-1)
# - Output format: json

# Verify configuration
aws sts get-caller-identity
```

### 3️⃣ Deploy Infrastructure (15 minutes)

```bash
# Make scripts executable
chmod +x deploy.sh cleanup.sh

# Deploy the stack
./deploy.sh library-rag-dev us-east-1

# ⏳ Wait 15 minutes for deployment
# The script will show progress and final outputs
```

**What gets created:**
- ✅ SageMaker Notebook Instance
- ✅ OpenSearch Domain (Vector Database)
- ✅ S3 Bucket for data storage
- ✅ IAM Roles for permissions

### 4️⃣ Setup Data Pipeline (10 minutes)

After infrastructure is deployed:

```bash
# Option A: Run complete automated pipeline
python main.py

# Option B: Run steps individually
python src/data_preparation.py
python src/embedding_generation.py
python src/opensearch_indexing.py
```

**Note:** You'll need to deploy SageMaker models first (see below).

### 5️⃣ Deploy SageMaker Models (5 minutes)

Open Python and run:

```python
from src.embedding_generation import EmbeddingGenerator

# Deploy embedding model
generator = EmbeddingGenerator(region_name='us-east-1')
endpoint = generator.deploy_embedding_model(
    endpoint_name="library-embedding-endpoint",
    instance_type='ml.m5.xlarge'
)

# Update .env file with the endpoint name
print(f"Endpoint deployed: {endpoint}")
```

### 6️⃣ Test Your RAG System (2 minutes)

```python
from src.rag_query import RAGQuerySystem

# Initialize (use endpoints from your .env)
rag = RAGQuerySystem(
    opensearch_endpoint="your-opensearch-endpoint",
    embedding_endpoint="library-embedding-endpoint",
    llm_endpoint="your-llm-endpoint",  # Optional
    region="us-east-1"
)

# Ask a question!
result = rag.query(
    "I want exciting adventure books with pirates",
    num_books=5,
    return_books=True
)

print(result['recommendation'])
```

Or use interactive mode:

```bash
python src/rag_query.py
```

## 🎯 Common Use Cases

### Find Similar Books

```python
result = rag.query("Books like Lord of the Rings")
```

### Filter by Genre

```python
result = rag.query(
    "Science fiction",
    filters={"genre": "Science Fiction"}
)
```

### Get Quick Reads

```python
result = rag.query(
    "Short books for beach reading",
    filters={"reading_level": "Quick Read"}
)
```

## 🧹 Cleanup (When Done)

**IMPORTANT:** Delete resources to avoid charges!

```bash
# Delete everything
./cleanup.sh library-rag-dev us-east-1

# Follow prompts to confirm deletion
```

## 💰 Cost Breakdown

**Estimated costs for 8 hours of testing:**

| Resource | Cost |
|----------|------|
| SageMaker Notebook (8 hours) | $1.50 |
| SageMaker Endpoint (8 hours) | $5.00 |
| OpenSearch (8 hours) | $1.00 |
| S3 Storage | $0.10 |
| **Total** | **~$7.60** |

**Cost Optimization:**
- Stop notebook when not in use
- Delete endpoints after testing
- Use t3.small instances for development

## 🐛 Troubleshooting

### Issue: "Stack creation failed"
```bash
# Check stack events
aws cloudformation describe-stack-events \
  --stack-name library-rag-dev \
  --max-items 10
```

### Issue: "Endpoint not found"
```bash
# List all endpoints
aws sagemaker list-endpoints

# Check endpoint status
aws sagemaker describe-endpoint \
  --endpoint-name your-endpoint-name
```

### Issue: "OpenSearch connection timeout"
```bash
# Verify domain is active
aws opensearch describe-domain \
  --domain-name library-rag-vector-db
```

### Issue: "Module not found"
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

## 📚 Next Steps

After basic setup:

1. **Add Your Own Books**
   - Replace `data/raw/library_books_raw.csv`
   - Run `python src/data_preparation.py`
   - Re-generate embeddings and re-index

2. **Customize LLM Responses**
   - Edit `src/rag_query.py`
   - Modify `format_context_for_llm()` method
   - Adjust temperature and parameters

3. **Improve Search Quality**
   - Try different embedding models
   - Tune OpenSearch parameters
   - Add more book metadata

4. **Build a Web Interface**
   - Use Flask or FastAPI
   - Create REST API endpoints
   - Deploy with Lambda + API Gateway

## 🎓 Learning Resources

- [AWS SageMaker Docs](https://docs.aws.amazon.com/sagemaker/)
- [OpenSearch Vector Search](https://opensearch.org/docs/latest/search-plugins/knn/index/)
- [RAG Explained](https://aws.amazon.com/what-is/retrieval-augmented-generation/)
- [HuggingFace Models](https://huggingface.co/models)

## ❓ Need Help?

1. Check the [README.md](README.md) for detailed documentation
2. Review troubleshooting section above
3. Check AWS service health status
4. Open a GitHub issue

---

**Time to first query: ~30 minutes**  
**Happy querying! 📚🤖**
