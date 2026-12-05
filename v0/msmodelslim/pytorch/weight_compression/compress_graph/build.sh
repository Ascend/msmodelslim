#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

SCRIPT_PATH=$(cd "$(dirname "$0")"; pwd)
cd "$SCRIPT_PATH"

if [ ! -d "build" ]; then
  mkdir build
  echo "build create successfully."
else
  echo "build does not exists."
fi

export ASCEND_HOME_PATH=$1

rm -rf ./build/*
cd build
cmake ..
make -j12
cd ..
chmod 550 -R build
