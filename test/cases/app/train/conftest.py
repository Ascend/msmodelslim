#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Shared mocks for app/train tests run directly from a source checkout."""

from testing_utils.mock import mock_init_config, mock_kia_library, mock_security_library

mock_init_config()
mock_kia_library()
mock_security_library()
