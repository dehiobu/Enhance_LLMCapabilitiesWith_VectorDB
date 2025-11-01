#!/bin/bash
#===============================================================================
# Library RAG Solution Deployment Script
#===============================================================================
# This script automates the deployment of the complete RAG infrastructure.
# It creates all AWS resources using CloudFormation and configures the system.
#
# Usage: ./deploy.sh [stack-name] [region]
# Example: ./deploy.sh library-rag-prod us-east-1
#===============================================================================

set -e  # Exit on error

# =============================================================================
# CONFIGURATION
# =============================================================================

# Default values
STACK_NAME="${1:-library-rag-dev}"
AWS_REGION="${2:-us-east-1}"
PROJECT_NAME="LibraryRAG"
TEMPLATE_FILE="infrastructure/cloudformation-template.yaml"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# Print colored messages
print_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

# Print section header
print_header() {
    echo -e "\n${BLUE}═══════════════════════════════════════════════════════════${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}\n"
}

# Check if AWS CLI is installed
check_aws_cli() {
    if ! command -v aws &> /dev/null; then
        print_error "AWS CLI is not installed. Please install it first."
        echo "Visit: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html"
        exit 1
    fi
    print_success "AWS CLI is installed"
}

# Check if AWS credentials are configured
check_aws_credentials() {
    if ! aws sts get-caller-identity &> /dev/null; then
        print_error "AWS credentials are not configured."
        echo "Run: aws configure"
        exit 1
    fi
    
    ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
    print_success "AWS credentials configured for account: $ACCOUNT_ID"
}

# Validate CloudFormation template
validate_template() {
    print_info "Validating CloudFormation template..."
    
    if aws cloudformation validate-template \
        --template-body file://$TEMPLATE_FILE \
        --region $AWS_REGION &> /dev/null; then
        print_success "Template validation passed"
    else
        print_error "Template validation failed"
        exit 1
    fi
}

# Check if stack already exists
check_stack_exists() {
    if aws cloudformation describe-stacks \
        --stack-name $STACK_NAME \
        --region $AWS_REGION &> /dev/null; then
        return 0  # Stack exists
    else
        return 1  # Stack doesn't exist
    fi
}

# Deploy CloudFormation stack
deploy_stack() {
    print_header "Deploying CloudFormation Stack"
    
    if check_stack_exists; then
        print_warning "Stack $STACK_NAME already exists. Updating..."
        OPERATION="update-stack"
    else
        print_info "Creating new stack: $STACK_NAME"
        OPERATION="create-stack"
    fi
    
    # Deploy the stack
    aws cloudformation $OPERATION \
        --stack-name $STACK_NAME \
        --template-body file://$TEMPLATE_FILE \
        --parameters \
            ParameterKey=ProjectName,ParameterValue=$PROJECT_NAME \
        --capabilities CAPABILITY_NAMED_IAM \
        --region $AWS_REGION \
        --tags \
            Key=Project,Value=$PROJECT_NAME \
            Key=Environment,Value=development \
            Key=ManagedBy,Value=CloudFormation
    
    print_info "Waiting for stack operation to complete..."
    print_warning "This may take 10-15 minutes..."
    
    # Wait for stack operation to complete
    if [ "$OPERATION" = "create-stack" ]; then
        aws cloudformation wait stack-create-complete \
            --stack-name $STACK_NAME \
            --region $AWS_REGION
    else
        aws cloudformation wait stack-update-complete \
            --stack-name $STACK_NAME \
            --region $AWS_REGION
    fi
    
    print_success "Stack deployed successfully!"
}

# Get stack outputs
get_stack_outputs() {
    print_header "Stack Outputs"
    
    # Fetch all outputs from the stack
    OUTPUTS=$(aws cloudformation describe-stacks \
        --stack-name $STACK_NAME \
        --region $AWS_REGION \
        --query 'Stacks[0].Outputs' \
        --output json)
    
    # Parse and display key outputs
    DATA_BUCKET=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="DataBucketName") | .OutputValue')
    OPENSEARCH_ENDPOINT=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="OpenSearchDomainEndpoint") | .OutputValue')
    SAGEMAKER_URL=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="SageMakerNotebookURL") | .OutputValue')
    
    echo "📦 Data Bucket: $DATA_BUCKET"
    echo "🔍 OpenSearch Endpoint: $OPENSEARCH_ENDPOINT"
    echo "📓 SageMaker Notebook URL: $SAGEMAKER_URL"
    
    # Save outputs to file for later use
    echo $OUTPUTS | jq '.' > stack-outputs.json
    print_success "Outputs saved to stack-outputs.json"
}

# Upload sample data to S3
upload_sample_data() {
    print_header "Uploading Sample Data"
    
    DATA_BUCKET=$(aws cloudformation describe-stacks \
        --stack-name $STACK_NAME \
        --region $AWS_REGION \
        --query 'Stacks[0].Outputs[?OutputKey==`DataBucketName`].OutputValue' \
        --output text)
    
    if [ -f "data/raw/library_books_raw.csv" ]; then
        print_info "Uploading sample book data to S3..."
        aws s3 cp data/raw/library_books_raw.csv \
            s3://$DATA_BUCKET/raw/library_books_raw.csv \
            --region $AWS_REGION
        print_success "Sample data uploaded to s3://$DATA_BUCKET/raw/"
    else
        print_warning "Sample data file not found. Skipping upload."
    fi
}

# Create environment configuration file
create_env_file() {
    print_header "Creating Environment Configuration"
    
    # Get outputs
    OUTPUTS=$(aws cloudformation describe-stacks \
        --stack-name $STACK_NAME \
        --region $AWS_REGION \
        --query 'Stacks[0].Outputs' \
        --output json)
    
    DATA_BUCKET=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="DataBucketName") | .OutputValue')
    OPENSEARCH_ENDPOINT=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="OpenSearchDomainEndpoint") | .OutputValue')
    OPENSEARCH_DOMAIN=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="OpenSearchDomainName") | .OutputValue')
    
    # Create .env file
    cat > .env << EOF
# =============================================================================
# Library RAG Solution - Environment Configuration
# Generated: $(date)
# =============================================================================

# AWS Configuration
AWS_REGION=$AWS_REGION
AWS_ACCOUNT_ID=$ACCOUNT_ID

# Stack Information
STACK_NAME=$STACK_NAME
PROJECT_NAME=$PROJECT_NAME

# S3 Configuration
DATA_BUCKET=$DATA_BUCKET

# OpenSearch Configuration
OPENSEARCH_ENDPOINT=$OPENSEARCH_ENDPOINT
OPENSEARCH_DOMAIN=$OPENSEARCH_DOMAIN
OPENSEARCH_INDEX_NAME=library_books

# SageMaker Endpoints (Update these after deploying models)
EMBEDDING_ENDPOINT_NAME=embedding-model-endpoint
LLM_ENDPOINT_NAME=llm-falcon-endpoint

# Application Settings
EMBEDDING_DIMENSION=384
MAX_SEARCH_RESULTS=10
EOF
    
    print_success "Environment configuration created: .env"
    print_info "Update the endpoint names after deploying SageMaker models"
}

# Display next steps
show_next_steps() {
    print_header "Deployment Complete! 🎉"
    
    cat << EOF
${GREEN}Your Library RAG infrastructure is now deployed!${NC}

${YELLOW}Next Steps:${NC}

1. ${BLUE}Install Python dependencies:${NC}
   pip install -r requirements.txt

2. ${BLUE}Prepare your book data:${NC}
   python src/data_preparation.py

3. ${BLUE}Deploy SageMaker models:${NC}
   - Open the SageMaker Notebook URL (from outputs)
   - Deploy embedding model
   - Deploy LLM model
   - Update endpoint names in .env file

4. ${BLUE}Generate embeddings:${NC}
   python src/embedding_generation.py

5. ${BLUE}Index data in OpenSearch:${NC}
   python src/opensearch_indexing.py

6. ${BLUE}Test the RAG system:${NC}
   python src/rag_query.py

${YELLOW}Useful Commands:${NC}
- View stack status: aws cloudformation describe-stacks --stack-name $STACK_NAME --region $AWS_REGION
- View logs: aws logs tail /aws/sagemaker/NotebookInstances/$PROJECT_NAME-Notebook --follow
- Delete stack: aws cloudformation delete-stack --stack-name $STACK_NAME --region $AWS_REGION

${RED}Important:${NC} Remember to delete the stack when done to avoid charges!

EOF
}

# =============================================================================
# MAIN EXECUTION
# =============================================================================

main() {
    print_header "Library RAG Solution Deployment"
    
    echo "Stack Name: $STACK_NAME"
    echo "AWS Region: $AWS_REGION"
    echo "Project Name: $PROJECT_NAME"
    echo ""
    
    # Pre-flight checks
    print_info "Running pre-flight checks..."
    check_aws_cli
    check_aws_credentials
    validate_template
    
    # Get confirmation before deploying
    echo ""
    read -p "Do you want to proceed with deployment? (yes/no): " -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]es$ ]]; then
        print_warning "Deployment cancelled"
        exit 0
    fi
    
    # Deploy infrastructure
    deploy_stack
    
    # Post-deployment steps
    get_stack_outputs
    upload_sample_data
    create_env_file
    
    # Show next steps
    show_next_steps
}

# Run main function
main
