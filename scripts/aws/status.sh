#!/usr/bin/env bash
# What is running and what it costs so far; GPU quota requests; optional terminate.
#   bash scripts/aws/status.sh [--terminate INSTANCE_ID]
set -euo pipefail
source "$(dirname "$0")/config.sh"
if [ "${1:-}" = "--terminate" ]; then
  $AWS ec2 terminate-instances --instance-ids "$2" --query 'TerminatingInstances[0].CurrentState.Name' --output text
  exit
fi
echo "== instances (project $PROJECT)"
$AWS ec2 describe-instances --filters Name=tag:project,Values="$PROJECT" \
  Name=instance-state-name,Values=pending,running,stopping,shutting-down \
  --query 'Reservations[].Instances[].[InstanceId, Tags[?Key==`Name`]|[0].Value, InstanceType, State.Name, PublicIpAddress, LaunchTime]' \
  --output table
echo "== GPU quota requests"
$AWS service-quotas list-requested-service-quota-change-history --service-code ec2 \
  --query 'RequestedQuotas[].[QuotaName, DesiredValue, Status]' --output table
