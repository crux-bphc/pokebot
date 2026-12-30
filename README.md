# pokebot

A Pokémon battle bot that trains a small neural network with [PPO](https://arxiv.org/abs/1707.06347) on Gen 1 OU battles, using [metamon](https://github.com/UT-Austin-RPL/metamon) and a local [Pokémon Showdown](https://github.com/smogon/pokemon-showdown) server.

## Setup

You need [git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/getting-started/installation/), [Node.js](https://nodejs.org/en/download) with npm, and about 7 GB of free disk space. A GPU is optional.

1. Clone the repo:

   ```sh
   git clone https://github.com/crux-bphc/pokebot.git
   cd pokebot
   ```

2. Download [metamon](https://github.com/UT-Austin-RPL/metamon) and its Pokémon Showdown server:

   ```sh
   git clone --recursive https://github.com/UT-Austin-RPL/metamon.git vendor/metamon
   ```

3. Install the Python packages:

   ```sh
   uv sync
   ```

4. Install and start the Showdown server, and leave it running:

   ```sh
   cd vendor/metamon/server/pokemon-showdown
   npm install
   node pokemon-showdown start --no-security
   ```

5. In a second terminal, start training from the `pokebot` folder:

   ```sh
   export METAMON_CACHE_DIR=.cache/metamon
   uv run metamon/ppo.py
   ```
