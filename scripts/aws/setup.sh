#!/usr/bin/env bash
# One-time AWS setup for training runs; safe to re-run (each step skips what already exists).
#   bash scripts/aws/setup.sh
# Creates: an S3 bucket for code, data and results; an instance role that can only use that
# bucket; an SSH key pair; and a security group that allows SSH from your current IP only.
set -euo pipefail
source "$(dirname "$0")/config.sh"
BUCKET=$(bucket_name)

if $AWS s3api head-bucket --bucket "$BUCKET" >/dev/null 2>&1; then
  echo "bucket $BUCKET exists"
else
  $AWS s3api create-bucket --bucket "$BUCKET" >/dev/null
  $AWS s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
  echo "created bucket $BUCKET"
fi

if $AWS iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  echo "role $ROLE exists"
else
  $AWS iam create-role --role-name "$ROLE" --assume-role-policy-document '{
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]}' >/dev/null
  echo "created role $ROLE"
fi
# Only this bucket: a compromised instance cannot touch anything else in the account.
$AWS iam put-role-policy --role-name "$ROLE" --policy-name smolncm-bucket --policy-document "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [
    {\"Effect\": \"Allow\", \"Action\": [\"s3:ListBucket\"], \"Resource\": \"arn:aws:s3:::$BUCKET\"},
    {\"Effect\": \"Allow\", \"Action\": [\"s3:GetObject\", \"s3:PutObject\", \"s3:DeleteObject\"], \"Resource\": \"arn:aws:s3:::$BUCKET/*\"}]}"
if ! $AWS iam get-instance-profile --instance-profile-name "$ROLE" >/dev/null 2>&1; then
  $AWS iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
  $AWS iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
  echo "created instance profile $ROLE (takes ~10 s to become usable)"
fi

if [ -f "$KEY_FILE" ] && $AWS ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
  echo "key pair $KEY_NAME exists ($KEY_FILE)"
else
  $AWS ec2 delete-key-pair --key-name "$KEY_NAME" >/dev/null 2>&1 || true
  umask 077
  $AWS ec2 create-key-pair --key-name "$KEY_NAME" --key-type ed25519 --query KeyMaterial --output text > "$KEY_FILE"
  echo "created key pair $KEY_NAME -> $KEY_FILE"
fi

VPC=$($AWS ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$($AWS ec2 describe-security-groups --filters Name=group-name,Values="$SECURITY_GROUP" Name=vpc-id,Values="$VPC" \
  --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$($AWS ec2 create-security-group --group-name "$SECURITY_GROUP" --vpc-id "$VPC" \
    --description "SSH to smolncm training instances from the owner IP only" --query GroupId --output text)
  echo "created security group $SG"
else
  echo "security group $SG exists"
fi
echo "setup done: bucket $BUCKET, role $ROLE, key $KEY_NAME, security group $SG"
