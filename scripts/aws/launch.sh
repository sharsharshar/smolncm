#!/usr/bin/env bash
# Launch one training instance that runs a job, syncs to S3 and terminates itself.
#   bash scripts/aws/launch.sh --name tok-long --type p5.4xlarge --hours 3 [--spot] [--disk 300] \
#     [--pull "data/tokenizer"] [--sync "runs/tok-long"] -- python scripts/train_tokenizer.py ...
# --sync paths (default runs/<name>) are pulled at start and pushed every 5 min and at the end;
# --pull paths are inputs, downloaded only. The committed HEAD is shipped, so commit first.
set -euo pipefail
source "$(dirname "$0")/config.sh"
NAME="" TYPE="" HOURS="" SPOT=0 DISK=200 SYNC="" PULL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME=$2; shift 2 ;;
    --type) TYPE=$2; shift 2 ;;
    --hours) HOURS=$2; shift 2 ;;
    --spot) SPOT=1; shift ;;
    --disk) DISK=$2; shift 2 ;;
    --sync) SYNC=$2; shift 2 ;;
    --pull) PULL=$2; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
[ -n "$NAME" ] && [ -n "$TYPE" ] && [ -n "$HOURS" ] && [ $# -gt 0 ] || {
  sed -n '2,6p' "$0"; exit 1; }
SYNC=${SYNC:-runs/$NAME}
[[ "$NAME" =~ ^[a-z0-9-]+$ ]] || { echo "--name: lowercase letters, digits and dashes only" >&2; exit 1; }
[[ "$HOURS" =~ ^[0-9]+$ ]] && [ "$HOURS" -ge 1 ] || { echo "--hours must be a whole number >= 1" >&2; exit 1; }

ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
BUCKET=$(bucket_name)
git -C "$ROOT" diff --quiet HEAD -- || echo "warning: uncommitted changes are NOT shipped (HEAD $(git -C "$ROOT" rev-parse --short HEAD))"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git -C "$ROOT" archive --format=tar.gz -o "$TMP/code.tar.gz" HEAD
$AWS s3 cp --only-show-errors "$TMP/code.tar.gz" "s3://$BUCKET/code/$NAME.tar.gz"

{
  echo "#!/usr/bin/env bash"
  printf 'JOB=%q BUCKET=%q REGION=%q HOURS=%q SYNC_DIRS=%q PULL_DIRS=%q\n' "$NAME" "$BUCKET" "$REGION" "$HOURS" "$SYNC" "$PULL"
  printf 'JOB_CMD_B64=%q\n' "$(printf '%q ' "$@" | base64 -w0)"
  sed 1d "$(dirname "$0")/bootstrap.sh"
} > "$TMP/user-data.sh"

VPC=$($AWS ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$($AWS ec2 describe-security-groups --filters Name=group-name,Values="$SECURITY_GROUP" Name=vpc-id,Values="$VPC" \
  --query 'SecurityGroups[0].GroupId' --output text)
MY_IP=$(curl -s https://checkip.amazonaws.com)
$AWS ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MY_IP/32" >/dev/null 2>&1 || true

MARKET=()
[ "$SPOT" = 1 ] && MARKET=(--instance-market-options \
  '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time","InstanceInterruptionBehavior":"terminate"}}')
# GPU capacity runs out one availability zone at a time, so try every zone that offers the type.
ZONES=$($AWS ec2 describe-instance-type-offerings --location-type availability-zone \
  --filters Name=instance-type,Values="$TYPE" --query 'InstanceTypeOfferings[].Location' --output text)
ID=""
for ZONE in $ZONES; do
  SUBNET=$($AWS ec2 describe-subnets --filters Name=vpc-id,Values="$VPC" Name=availability-zone,Values="$ZONE" \
    Name=default-for-az,Values=true --query 'Subnets[0].SubnetId' --output text)
  [ "$SUBNET" = "None" ] && continue
  if ID=$($AWS ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name "$KEY_NAME" \
      --subnet-id "$SUBNET" --security-group-ids "$SG" --iam-instance-profile Name="$ROLE" \
      --instance-initiated-shutdown-behavior terminate "${MARKET[@]}" \
      --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$DISK,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]" \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=project,Value=$PROJECT}]" \
      --user-data "file://$TMP/user-data.sh" --query 'Instances[0].InstanceId' --output text 2>"$TMP/err"); then
    break
  fi
  ID=""
  grep -q InsufficientInstanceCapacity "$TMP/err" || { cat "$TMP/err" >&2; exit 1; }
  echo "no $TYPE capacity in $ZONE, trying the next zone"
done
[ -n "$ID" ] || { echo "no $TYPE capacity in any zone ($ZONES); try again later or another type" >&2; exit 2; }
echo "launched $ID ($TYPE in $ZONE$( [ "$SPOT" = 1 ] && echo ", spot"), job $NAME, cap $HOURS h)"
$AWS ec2 wait instance-running --instance-ids "$ID"
IP=$($AWS ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
cat <<EOF
running at $IP
  watch the job:  ssh -i $KEY_FILE ubuntu@$IP 'tail -f /var/log/smolncm-job.log'
  results:        $AWS s3 ls s3://$BUCKET/runs/_jobs/$NAME/
  stop it now:    bash scripts/aws/status.sh --terminate $ID
EOF
