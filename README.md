# Library Book Recommendation System - RAG Solution

A complete Retrieval Augmented Generation (RAG) system for providing intelligent book recommendations using AWS services. This solution combines semantic search with large language models to deliver natural, conversational book recommendations.

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Deployment](#deployment)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Cost Estimation](#cost-estimation)
- [Cleanup](#cleanup)

## 🎯 Overview

This solution implements a complete RAG (Retrieval Augmented Generation) pipeline for a library book recommendation system. When users ask about books, the system:

1. **Converts** the query into a numerical vector (embedding)
2. **Searches** a vector database for semantically similar books
3. **Retrieves** the most relevant matches
4. **Generates** a natural, conversational recommendation using an LLM

### What is RAG?

**Retrieval Augmented Generation (RAG)** combines two powerful AI techniques:
- **Retrieval**: Find relevant information from a knowledge base
- **Generation**: Use an LLM to create human-like responses

This approach provides accurate, contextual responses grounded in your actual data.

### What is an Embedded Vector Database?

An **embedded vector database** stores numerical representations (vectors) of your data:
- Each book description is converted to a list of numbers (e.g., [0.23, -0.45, 0.87, ...])
- Similar meanings produce similar vectors
- Enables "semantic search" that understands context, not just keywords

**Example:**
- Query: "exciting adventure books"
- Also finds: "thrilling journey", "action-packed tale", "heroic quest"
- Traditional keyword search would miss these!

## 🏗️ Architecture

### AWS Services Used

```
┌─────────────┐
│   User      │
│   Query     │
└──────┬──────┘
       │
       ▼
┌────────────────────────────────────┐
│   Amazon SageMaker Studio          │
│  ┌──────────────────────────────┐  │
│  │ Jupyter Notebook             │  │
│  │ (Orchestration)              │  │
│  └──────────────────────────────┘  │
│  ┌──────────────────────────────┐  │
│  │ Embedding Model              │  │
│  │ (Text → Vectors)             │  │
│  └──────────────────────────────┘  │
│  ┌──────────────────────────────┐  │
│  │ LLM Model (Falcon 7B)        │  │
│  │ (Generate Recommendations)   │  │
│  └──────────────────────────────┘  │
└────────────────────────────────────┘
       │                 ▲
       ▼                 │
┌──────────────────┐     │
│  Amazon          │     │
│  OpenSearch      │◄────┘
│  Service         │
│  (Vector DB)     │
└──────────────────┘
       │
       ▼
┌──────────────────┐
│  Amazon S3       │
│  (Data Storage)  │
└──────────────────┘
```

### Components

- **Amazon SageMaker**: Hosts ML models and Jupyter notebooks
- **Amazon OpenSearch Service**: Vector database for semantic search
- **Amazon S3**: Storage for book data and models
- **IAM**: Security and access control
- **CloudFormation**: Infrastructure as Code deployment

## ✨ Features

- **Semantic Search**: Understands meaning, not just keywords
- **Natural Language Recommendations**: Human-like responses from LLM
- **Scalable**: Handles thousands of books efficiently
- **Fully Automated**: Infrastructure as Code deployment
- **Well-Documented**: Comprehensive code comments
- **Extensible**: Easy to add more books or modify behavior

## 📋 Prerequisites

### Required Tools

- **AWS Account** with appropriate permissions
- **AWS CLI** (v2.x or later) - [Installation Guide](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
- **Python 3.8+** - [Download](https://www.python.org/downloads/)
- **Git** - [Download](https://git-scm.com/downloads)
- **VS Code** (recommended) - [Download](https://code.visualstudio.com/)

### AWS Permissions Required

Your AWS user needs permissions for:
- CloudFormation (create/update/delete stacks)
- SageMaker (create notebooks, deploy models)
- OpenSearch (create/manage domains)
- S3 (create buckets, upload files)
- IAM (create roles and policies)

### Knowledge Prerequisites

Basic familiarity with:
- Python programming
- AWS services
- Command line operations
- Machine learning concepts (helpful but not required)

## 🚀 Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-repo/library-rag-solution.git
cd library-rag-solution
```

### Step 2: Configure AWS CLI

```bash
# Configure your AWS credentials
aws configure

# Verify configuration
aws sts get-caller-identity
```

### Step 3: Install Python Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 🚢 Deployment

### Automated Deployment (Recommended)

```bash
# Make deploy script executable
chmod +x deploy.sh

# Run deployment
./deploy.sh library-rag-dev us-east-1
```

The script will:
1. Validate CloudFormation template
2. Create AWS infrastructure
3. Upload sample data
4. Generate configuration files
5. Display next steps

**Deployment takes approximately 15-20 minutes.**

### Manual Deployment

If you prefer manual deployment:

```bash
# Validate template
aws cloudformation validate-template \
  --template-body file://infrastructure/cloudformation-template.yaml

# Deploy stack
aws cloudformation create-stack \
  --stack-name library-rag-dev \
  --template-body file://infrastructure/cloudformation-template.yaml \
  --parameters ParameterKey=ProjectName,ParameterValue=LibraryRAG \
  --capabilities CAPABILITY_NAMED_IAM \
  --region us-east-1

# Wait for completion
aws cloudformation wait stack-create-complete \
  --stack-name library-rag-dev \
  --region us-east-1
```

### Post-Deployment Setup

After infrastructure deployment:

1. **Deploy SageMaker Models**:
   ```python
   # In a Python environment
   from src.embedding_generation import EmbeddingGenerator
   
   generator = EmbeddingGenerator(region_name='us-east-1')
   endpoint = generator.deploy_embedding_model(
       endpoint_name="library-embedding-endpoint",
       instance_type='ml.m5.xlarge'
   )
   ```

2. **Prepare Data**:
   ```bash
   python src/data_preparation.py
   ```

3. **Generate Embeddings**:
   ```bash
   python src/embedding_generation.py
   ```

4. **Index in OpenSearch**:
   ```bash
   python src/opensearch_indexing.py
   ```

## 💻 Usage

### Using the RAG Query System

```python
from src.rag_query import RAGQuerySystem

# Initialize system
rag = RAGQuerySystem(
    opensearch_endpoint="search-xxx.us-east-1.es.amazonaws.com",
    embedding_endpoint="embedding-model-endpoint",
    llm_endpoint="llm-falcon-endpoint",
    region="us-east-1"
)

# Query for recommendations
result = rag.query(
    user_query="I want exciting adventure books with pirates",
    num_books=5,
    return_books=True
)

print(result['recommendation'])
```

### Interactive Mode

```bash
python src/rag_query.py
```

This launches an interactive CLI where you can ask questions continuously.

### Example Queries

```python
# Adventure books
"Looking for exciting adventure stories with pirates"

# Mystery novels
"I enjoy mystery novels set in Victorian England"

# Science fiction
"What science fiction books do you have about space exploration?"

# Quick reads
"I need a short book for a beach vacation"

# Filtered search
result = rag.query(
    user_query="Fantasy books",
    filters={"genre": "Fantasy", "pub_year": 2020}
)
```

## 📁 Project Structure

```
library-rag-solution/
│
├── infrastructure/
│   └── cloudformation-template.yaml    # IaC template
│
├── src/
│   ├── data_preparation.py            # Data cleaning
│   ├── embedding_generation.py        # Create embeddings
│   ├── opensearch_indexing.py         # Vector database
│   └── rag_query.py                   # Query system
│
├── data/
│   ├── raw/
│   │   └── library_books_raw.csv      # Sample data
│   └── processed/                     # Cleaned data
│
├── deploy.sh                          # Deployment script
├── requirements.txt                   # Python dependencies
├── .env                              # Environment config (generated)
└── README.md                         # This file
```

## ⚙️ Configuration

### Environment Variables

After deployment, edit `.env` file:

```bash
# AWS Configuration
AWS_REGION=us-east-1
AWS_ACCOUNT_ID=123456789012

# S3 Configuration
DATA_BUCKET=libraryrag-data-123456789012-us-east-1

# OpenSearch Configuration
OPENSEARCH_ENDPOINT=search-xxx.us-east-1.es.amazonaws.com
OPENSEARCH_INDEX_NAME=library_books

# SageMaker Endpoints
EMBEDDING_ENDPOINT_NAME=your-embedding-endpoint
LLM_ENDPOINT_NAME=your-llm-endpoint

# Application Settings
EMBEDDING_DIMENSION=384
MAX_SEARCH_RESULTS=10
```

### Customizing the Solution

#### Change Embedding Model

Edit `src/embedding_generation.py`:
```python
self.model_id = "sentence-transformers/all-mpnet-base-v2"  # Different model
self.embedding_dimension = 768  # Update dimension
```

#### Adjust Search Parameters

Edit `src/rag_query.py`:
```python
# Retrieve more/fewer books
retrieved_books = self.retrieve_relevant_books(
    query_vector=query_vector,
    k=10  # Change this number
)
```

#### Modify LLM Temperature

Edit `src/rag_query.py`:
```python
"parameters": {
    "temperature": 0.9,  # Higher = more creative (0.0-1.0)
    "top_p": 0.95
}
```

## 🔧 Troubleshooting

### Common Issues

#### 1. CloudFormation Stack Creation Fails

**Error**: "Insufficient permissions"
```bash
# Solution: Ensure your IAM user has required permissions
aws iam get-user
aws iam list-attached-user-policies --user-name YOUR_USERNAME
```

#### 2. OpenSearch Domain Not Accessible

**Error**: "Connection timeout"
```bash
# Solution: Check VPC settings and security groups
aws opensearch describe-domain --domain-name library-rag-vector-db
```

#### 3. SageMaker Endpoint Returns Errors

**Error**: "Model not found"
```bash
# Solution: Verify endpoint is running
aws sagemaker describe-endpoint --endpoint-name your-endpoint-name

# Check logs
aws logs tail /aws/sagemaker/Endpoints/your-endpoint-name --follow
```

#### 4. Python Import Errors

**Error**: "ModuleNotFoundError"
```bash
# Solution: Ensure virtual environment is activated and dependencies installed
pip install -r requirements.txt --upgrade
```

#### 5. S3 Upload Fails

**Error**: "Access Denied"
```bash
# Solution: Check bucket policy and IAM permissions
aws s3 ls s3://your-bucket-name
```

### Debugging Tips

1. **Enable Verbose Logging**:
   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```

2. **Check CloudFormation Events**:
   ```bash
   aws cloudformation describe-stack-events \
     --stack-name library-rag-dev \
     --max-items 20
   ```

3. **Verify OpenSearch Index**:
   ```python
   from src.opensearch_indexing import OpenSearchVectorDB
   
   db = OpenSearchVectorDB(endpoint, region)
   stats = db.get_index_stats()
   print(stats)
   ```

## 💰 Cost Estimation

### Monthly Cost Breakdown (us-east-1)

| Service | Resource | Estimated Cost |
|---------|----------|----------------|
| **SageMaker** | ml.t3.medium notebook (8hrs/day) | ~$30 |
| **SageMaker** | ml.m5.xlarge endpoint (inference) | ~$170 |
| **OpenSearch** | t3.small.search instance | ~$30 |
| **S3** | 10GB storage | ~$0.23 |
| **Data Transfer** | Minimal | ~$5 |
| **Total** | | **~$235/month** |

### Cost Optimization Tips

1. **Stop SageMaker endpoints when not in use**:
   ```bash
   aws sagemaker stop-notebook-instance \
     --notebook-instance-name LibraryRAG-Notebook
   ```

2. **Use smaller instances for testing**:
   - Development: ml.t3.medium
   - Production: ml.m5.xlarge

3. **Delete the stack when done**:
   ```bash
   ./cleanup.sh library-rag-dev us-east-1
   ```

4. **Use AWS Free Tier** where applicable

## 🧹 Cleanup

### Delete All Resources

```bash
# Delete CloudFormation stack (deletes all resources)
aws cloudformation delete-stack \
  --stack-name library-rag-dev \
  --region us-east-1

# Wait for deletion
aws cloudformation wait stack-delete-complete \
  --stack-name library-rag-dev \
  --region us-east-1
```

### Manual Cleanup

If automatic deletion fails:

```bash
# 1. Delete SageMaker endpoints
aws sagemaker delete-endpoint --endpoint-name your-embedding-endpoint
aws sagemaker delete-endpoint --endpoint-name your-llm-endpoint

# 2. Empty S3 bucket
aws s3 rm s3://your-bucket-name --recursive

# 3. Delete OpenSearch domain
aws opensearch delete-domain --domain-name library-rag-vector-db

# 4. Delete CloudFormation stack
aws cloudformation delete-stack --stack-name library-rag-dev
```

## 📚 Additional Resources

- [AWS SageMaker Documentation](https://docs.aws.amazon.com/sagemaker/)
- [Amazon OpenSearch Service Guide](https://docs.aws.amazon.com/opensearch-service/)
- [RAG Architecture Patterns](https://docs.aws.amazon.com/prescriptive-guidance/latest/patterns/use-retrieval-augmented-generation-rag-with-amazon-bedrock-and-amazon-opensearch-service.html)
- [HuggingFace Models](https://huggingface.co/models)

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙋 Support

For issues or questions:
- Open a GitHub issue
- Check the troubleshooting section
- Review AWS service documentation

---

**Note**: This is a learning project based on SimpliLearn exercises. Always follow AWS best practices and security guidelines in production environments.
