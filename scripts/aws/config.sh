# Shared settings for the AWS scripts; sourced, not run.
PROFILE=${AWS_PROFILE:-smolncm}
REGION=${AWS_REGION:-us-east-1}
AWS="aws --profile $PROFILE --region $REGION"
PROJECT=smolncm
ROLE=smolncm-ec2
SECURITY_GROUP=smolncm-ssh
KEY_NAME=smolncm
KEY_FILE=$HOME/.ssh/smolncm-aws.pem
# The newest PyTorch Deep Learning AMI, looked up at launch so instances get current drivers.
AMI="resolve:ssm:/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.14-ubuntu-26.04/latest/ami-id"

account_id() { $AWS sts get-caller-identity --query Account --output text; }
bucket_name() { echo "$PROJECT-$(account_id)-$REGION"; }
