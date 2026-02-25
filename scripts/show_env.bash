#!/bin/bash

runcmd() {
  cmd="$@"
  echo ">>> $cmd"
  "$@" 2>&1
  echo
}

runcmd date
runcmd hostname
runcmd uname -a
runcmd cat /etc/os-release
runcmd free -h
runcmd nproc
runcmd lscpu
runcmd git rev-parse HEAD
runcmd uv --version
runcmd uv run python --version
