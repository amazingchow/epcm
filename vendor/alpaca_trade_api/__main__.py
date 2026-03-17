# Copyright 2018-2022 Alpaca Markets
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Vendored from https://github.com/alpacahq/alpaca-trade-api-python
# This file may have been modified for use in this project.

import argparse

from .rest import REST


def run(args):
    api = REST(**args)
    try:
        from IPython import embed

        embed()
    except ImportError:
        import code

        code.interact(local=locals())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-id", help="APCA_API_KEY_ID")
    parser.add_argument("--secret-key", help="APCA_API_SECRET_KEY")
    parser.add_argument("--base-url")
    args = parser.parse_args()

    run({k: v for k, v in vars(args).items() if v is not None})


if __name__ == "__main__":
    main()
