#!/bin/bash
#===============================================================================
# Cleanup Script - Delete Library RAG Solution Resources
#===============================================================================
# This script safely deletes all AWS resources created by the RAG solution.
# Use this to avoid ongoing charges when you're done with the solution.
#
# Usage: ./cleanup.sh [stack-name] [region]
# Example: ./cleanup.sh library-rag-dev us-east-1
#===============================================================================

set -e  # Exit on error

# =============================================================================
# CONFIGURATION
# =============================================================================

STACK_NAME="${1:-library-rag-dev}"
AWS_REGION="${2:-us-east-1}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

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

print_header() {
    echo -e "\n${BLUE}═══════════════════════════════════════════════════════════${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}\n"
}

# =============================================================================
# CLEANUP FUNCTIONS
# =============================================================================

# Get stack outputs before deletion
get_resource_names() {
    print_info "Retrieving resource names from stack..."
    
    # Check if stack exists
    if ! aws cloudformation describe-stacks \
        --stack-name $STACK_NAME \
        --region $AWS_REGION &> /dev/null; then
        print_warning "Stack $STACK_NAME does not exist in region $AWS_REGION"
        return 1
    fi
    
    # Get outputs
    OUTPUTS=$(aws cloudformation describe-stacks \
        --stack-name $STACK_NAME \
        --region $AWS_REGION \
        --query 'Stacks[0].Outputs' \
        --output json 2>/dev/null || echo "[]")
    
    # Parse resource names
    DATA_BUCKET=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="DataBucketName") | .OutputValue' 2>/dev/null || echo "")
    OPENSEARCH_DOMAIN=$(echo $OUTPUTS | jq -r '.[] | select(.OutputKey=="OpenSearchDomainName") | .OutputValue' 2>/dev/null || echo "")
    
    print_info "Resources found:"
    echo "  - Data Bucket: ${DATA_BUCKET:-Not found}"
    echo "  - OpenSearch Domain: ${OPENSEARCH_DOMAIN:-Not found}"
}

# Delete SageMaker endpoints
delete_sagemaker_endpoints() {
    print_header "Deleting SageMaker Endpoints"
    
    # Get all endpoints matching our naming pattern
    ENDPOINTS=$(aws sagemaker list-endpoints \
        --region $AWS_REGION \
        --query 'Endpoints[?contains(EndpointName, `library`) || contains(EndpointName, `embedding`) || contains(EndpointName, `llm`)].EndpointName' \
        --output text)
    
    if [ -z "$ENDPOINTS" ]; then
        print_info "No SageMaker endpoints found to delete"
        return
    fi
    
    for endpoint in $ENDPOINTS; do
        print_info "Deleting endpoint: $endpoint"
        
        # Delete endpoint
        aws sagemaker delete-endpoint \
            --endpoint-name $endpoint \
            --region $AWS_REGION 2>/dev/null || print_warning "Failed to delete endpoint $endpoint"
        
        # Delete endpoint configuration
        aws sagemaker delete-endpoint-config \
            --endpoint-config-name $endpoint \
            --region $AWS_REGION 2>/dev/null || print_warning "Failed to delete endpoint config $endpoint"
        
        print_success "Deleted endpoint: $endpoint"
    done
}

# Empty and prepare S3 bucket for deletion
empty_s3_bucket() {
    print_header "Emptying S3 Bucket"
    
    if [ -z "$DATA_BUCKET" ]; then
        print_warning "No S3 bucket found to empty"
        return
    fi
    
    # Check if bucket exists
    if ! aws s3 ls s3://$DATA_BUCKET --region $AWS_REGION &> /dev/null; then
        print_warning "Bucket $DATA_BUCKET does not exist or is not accessible"
        return
    fi
    
    print_info "Emptying bucket: $DATA_BUCKET"
    
    # Delete all objects
    aws s3 rm s3://$DATA_BUCKET --recursive --region $AWS_REGION
    
    # Delete all versions (if versioning enabled)
    VERSIONS=$(aws s3api list-object-versions \
        --bucket $DATA_BUCKET \
        --region $AWS_REGION \
        --query 'Versions[].{Key:Key,VersionId:VersionId}' \
        --output json 2>/dev/null || echo "[]")
    
    if [ "$VERSIONS" != "[]" ] && [ "$VERSIONS" != "" ]; then
        print_info "Deleting object versions..."
        echo $VERSIONS | jq -r '.[] | "\(.Key) \(.VersionId)"' | while read key version; do
            aws s3api delete-object \
                --bucket $DATA_BUCKET \
                --key "$key" \
                --version-id "$version" \
                --region $AWS_REGION &> /dev/null
        done
    fi
    
    # Delete delete markers
    DELETE_MARKERS=$(aws s3api list-object-versions \
        --bucket $DATA_BUCKET \
        --region $AWS_REGION \
        --query 'DeleteMarkers[].{Key:Key,VersionId:VersionId}' \
        --output json 2>/dev/null || echo "[]")
    
    if [ "$DELETE_MARKERS" != "[]" ] && [ "$DELETE_MARKERS" != "" ]; then
        print_info "Deleting delete markers..."
        echo $DELETE_MARKERS | jq -r '.[] | "\(.Key) \(.VersionId)"' | while read key version; do
            aws s3api delete-object \
                --bucket $DATA_BUCKET \
                --key "$key" \
                --version-id "$version" \
                --region $AWS_REGION &> /dev/null
        done
    fi
    
    print_success "S3 bucket emptied: $DATA_BUCKET"
}

# Delete CloudFormation stack
delete_cloudformation_stack() {
    print_header "Deleting CloudFormation Stack"
    
    # Check if stack exists
    if ! aws cloudformation describe-stacks \
        --stack-name $STACK_NAME \
        --region $AWS_REGION &> /dev/null; then
        print_warning "Stack $STACK_NAME does not exist"
        return
    fi
    
    print_info "Deleting stack: $STACK_NAME"
    print_warning "This will delete all remaining resources..."
    
    # Delete the stack
    aws cloudformation delete-stack \
        --stack-name $STACK_NAME \
        --region $AWS_REGION
    
    print_info "Waiting for stack deletion to complete..."
    print_warning "This may take 10-15 minutes..."
    
    # Wait for deletion
    aws cloudformation wait stack-delete-complete \
        --stack-name $STACK_NAME \
        --region $AWS_REGION 2>/dev/null && \
        print_success "Stack deleted successfully!" || \
        print_error "Stack deletion may have failed. Check AWS Console for details."
}

# Delete local files (optional)
cleanup_local_files() {
    print_header "Cleanup Local Files"
    
    print_warning "Do you want to delete local processed data files?"
    echo "This will delete:"
    echo "  - data/processed/*"
    echo "  - stack-outputs.json"
    echo "  - .env file"
    read -p "Delete local files? (yes/no): " -r
    
    if [[ $REPLY =~ ^[Yy]es$ ]]; then
        # Remove processed data
        if [ -d "data/processed" ]; then
            rm -rf data/processed/*
            print_success "Deleted processed data files"
        fi
        
        # Remove configuration files
        [ -f "stack-outputs.json" ] && rm stack-outputs.json && print_success "Deleted stack-outputs.json"
        [ -f ".env" ] && rm .env && print_success "Deleted .env file"
    else
        print_info "Keeping local files"
    fi
}

# Show resource summary
show_cleanup_summary() {
    print_header "Cleanup Summary"
    
    cat << EOF
${GREEN}Cleanup Complete!${NC}

The following resources have been deleted:
  ✅ SageMaker Endpoints and Endpoint Configs
  ✅ S3 Bucket (emptied and deleted via CloudFormation)
  ✅ OpenSearch Domain (deleted via CloudFormation)
  ✅ IAM Roles (deleted via CloudFormation)
  ✅ CloudFormation Stack

${YELLOW}Important Notes:${NC}
  - Check AWS Console to verify all resources are deleted
  - Some resources may take additional time to fully delete
  - Monitor your AWS bill to ensure charges have stopped
  - Consider checking for any orphaned resources

${BLUE}To verify deletion:${NC}
  aws cloudformation list-stacks --region $AWS_REGION --query 'StackSummaries[?StackName==\`$STACK_NAME\`]'

${GREEN}Thank you for using the Library RAG Solution!${NC}
EOF
}

# =============================================================================
# MAIN EXECUTION
# =============================================================================

main() {
    print_header "Library RAG Solution Cleanup"
    
    echo "Stack Name: $STACK_NAME"
    echo "AWS Region: $AWS_REGION"
    echo ""
    
    print_warning "This script will DELETE all resources created by the RAG solution!"
    print_warning "This action CANNOT be undone!"
    echo ""
    read -p "Are you sure you want to proceed? Type 'DELETE' to confirm: " -r
    echo ""
    
    if [ "$REPLY" != "DELETE" ]; then
        print_info "Cleanup cancelled"
        exit 0
    fi
    
    print_info "Starting cleanup process..."
    
    # Get resource names
    get_resource_names
    
    # Delete resources in order
    delete_sagemaker_endpoints
    empty_s3_bucket
    delete_cloudformation_stack
    cleanup_local_files
    
    # Show summary
    show_cleanup_summary
}

# Run main function
main
