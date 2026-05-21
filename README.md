# FightingICE Using CNN

## Overview

A deep reinforcement-learning-inspired game AI project using **Convolutional Neural Networks (CNNs)** for visual-based decision-making in the **FightingICE** game environment. The agent observes game state through visual frames, extracts features using a multi-branch CNN architecture, and selects combat actions via RL-inspired action prediction. This project demonstrates the integration of computer vision and game AI for interactive, real-time agent control.

**Live Model**: Pretrained agent model available (`myai_model.keras`)

## Problem Solved

Building effective game AI agents requires understanding both game mechanics and decision-making under uncertainty. This project bridges computer vision and reinforcement-learning-style exploration by:

- Eliminating manual feature engineering (agent learns from visual game state)
- - Demonstrating how CNNs can extract meaningful patterns from game observations
  - - Implementing RL-inspired experience replay and environment interaction
    - - Showing real-time action selection in a complex game environment
      - - Providing a reproducible starter framework for game AI research
       
        - ## Game-Agent Workflow
       
        - ```
          ┌──────────────────────┐
          │  FightingICE Game    │
          │  (Environment)       │
          └──────────┬───────────┘
                     │
                     ▼
          ┌──────────────────────┐
          │  Extract Game State  │
          │  (screen + audio)    │
          └──────────┬───────────┘
                     │
                     ▼
          ┌──────────────────────────────┐
          │  Preprocess Features          │
          │  (normalize, frame stacking)  │
          └──────────┬────────────────────┘
                     │
                     ▼
          ┌──────────────────────────────┐
          │  Multi-Branch CNN             │
          │  - State branch               │
          │  - Button history branch      │
          │  - Concatenate & predict      │
          └──────────┬────────────────────┘
                     │
                     ▼
          ┌──────────────────────┐
          │  Action Selection    │
          │  (policy logits)     │
          └──────────┬───────────┘
                     │
                     ▼
          ┌──────────────────────────┐
          │  Execute Action          │
          │  (send to game engine)   │
          └──────────┬───────────────┘
                     │
                     ▼
          ┌──────────────────────┐
          │  Environment Feedback│
          │  (reward, next state)│
          └──────────────────────┘
          ```

          ## Tech Stack

          - **Game Engine**: FightingICE (Java-based fighting game platform)
          - - **Deep Learning**: PyTorch (CNN policy networks)
            - - **Language**: Python 3
              - - **Core Libraries**:
                -   - `torch` / `torch.nn` – Neural network modeling
                    -   - `numpy` – Numerical computation
                        -   - `opencv-python` – Game frame processing
                            -   - `scikit-learn` – Data utilities
                                -   - `pandas` – Dataset handling
                                    -   - `matplotlib` – Visualization
                                     
                                        - ## Key Features
                                     
                                        - - **Multi-Branch CNN Architecture** (model.py): Two parallel convolutional branches processing game state and button history, concatenated into a policy head that outputs action logits
                                          - - **Game State Extraction** (MyAI.py, fi_features.py): Extracts visual features from FightingICE game frames (screen pixel data, audio sensor input, game state variables)
                                            - - **Feature Preprocessing** (fi_features.py): Normalizes and transforms raw game observations into CNN-compatible tensor format
                                              - - **Action Mapping** (fi_action_map.py): Maps CNN output logits to 6 discrete combat actions (attack, defense, movement, etc.)
                                                - - **Experience Replay Memory** (MyAI.py): Implements RL-inspired memory buffer for learning from past game interactions
                                                  - - **Real-Time Inference** (fightingice_runner.py): Runs CNN policy at game frame rate (~60 FPS) for responsive agent behavior
                                                    - - **Evaluation & Match Simulation** (eval.py, simulate_matches.py): Scripts for testing agent performance through automated gameplay
                                                      - - **Pretrained Model** (myai_model.keras): Saved neural network weights ready for deployment or fine-tuning
                                                       
                                                        - ## How to Run Locally
                                                       
                                                        - ### Prerequisites
                                                       
                                                        - - Python 3.8+
                                                          - - Java (FightingICE requires Java 8+)
                                                            - - pip (Python package manager)
                                                              - - ~500MB disk space (game engine + model)
                                                               
                                                                - ### Setup
                                                               
                                                                - 1. **Clone the repository**:
                                                                  2.    ```bash
                                                                           git clone https://github.com/machackgo/Fighting_ICE_Using_CNN.git
                                                                           cd Fighting_ICE_Using_CNN/cnn_fighting_agent_starter
                                                                           ```

                                                                        2. **Install dependencies**:
                                                                        3.    ```bash
                                                                                 pip install -r requirements.txt
                                                                                 ```

                                                                              3. **Verify FightingICE engine**:
                                                                              4.    - FightingICE game engine should be in `FightingICE-master/` or `DareFightingICE-7.0/`
                                                                                    -    - Check Java installation: `java -version`
                                                                                     
                                                                                         - 4. **Run a single match**:
                                                                                           5.    ```bash
                                                                                              python src/fightingice_runner.py
                                                                                              ```

                                                                                              5. **Evaluate agent performance**:
                                                                                                 ```bash
                                                                                                 python src/eval.py
                                                                                                 ```

                                                                                              6. **Train/fine-tune the model** (optional):
                                                                                                 ```bash
                                                                                                 python src/train.py
                                                                                                 ```

                                                                                              ### Directory Structure

                                                                                              ```
                                                                                              cnn_fighting_agent_starter/
                                                                                           ├── src/
                                                                                           │   ├── MyAI.py              # Main agent class (policy, learning loop)
                                                                                           │   ├── model.py             # MultiCNNPolicy PyTorch architecture
                                                                                           │   ├── fi_features.py       # FightingICE feature extraction
                                                                                           │   ├── fi_action_map.py     # Action space definition
                                                                                           │   ├── fightingice_runner.py # Game execution loop
                                                                                           │   ├── eval.py              # Evaluation/testing script
                                                                                           │   ├── train.py             # Training loop
                                                                                           │   ├── dataset.py           # SequenceDataset for experience replay
                                                                                           │   └── myai_model.keras     # Pretrained model weights
                                                                                           ├── data/                    # Training data & logs
                                                                                           ├── outputs/                 # Model checkpoints & results
                                                                                           └── requirements.txt         # Python dependencies
                                                                                           ```

                                                                                           ## Skills Demonstrated

                                                                                           ### Computer Vision & Deep Learning
                                                                                           - **CNN Architecture Design**: Multi-branch neural networks for feature fusion
                                                                                           - **Image Preprocessing**: Frame normalization, stacking, tensor conversion
                                                                                           - **Real-time Inference**: Deploying models in high-frequency game loops
                                                                                           - **Transfer Learning**: Leveraging pretrained patterns for game understanding

                                                                                           ### Game AI & RL-Inspired Design
                                                                                           - **Reinforcement-Learning-Style Experimentation**: Memory replay, environment interaction, policy optimization
                                                                                           - **Action Selection Logic**: Mapping CNN outputs (logits) to discrete game actions
                                                                                           - **Game Environment Integration**: Interfacing with Java-based FightingICE engine via Python bindings
                                                                                           - **Agent Evaluation**: Quantifying agent performance through match simulation and win rates

                                                                                           ### Software Engineering
                                                                                           - **Modular Architecture**: Separation of concerns (model, features, runner, evaluation)
                                                                                           - **Reproducibility**: Fixed random seeds, configurable hyperparameters (config.py)
                                                                                           - **Data Handling**: Dataset generation, sequence batching, experience replay
                                                                                           - **PyTorch Proficiency**: Custom training loops, model serialization, inference optimization

                                                                                           ## VeriBridge Proof Evidence

                                                                                           | Capability | File | Location | Details |
                                                                                           |---|---|---|---|
                                                                                           | Multi-Branch CNN Architecture | `model.py` | Lines 6-46 | MultiCNNPolicy class: state_cnn (32→64 channels) + buttons_cnn (32→64 channels) + policy head (128→K actions) |
                                                                                           | Game State Feature Extraction | `MyAI.py` | Lines 60-110 | get_screen_data(), get_audio_data(), _audio_to_state() methods |
                                                                                           | Action Mapping | `fi_action_map.py` | All | Maps CNN logits to 6 discrete combat actions |
                                                                                           | Experience Replay / Learning Memory | `MyAI.py` | Lines 120-150 | _learn_from_memory() with reward-based buffer storage |
                                                                                           | Real-Time Game Loop | `fightingice_runner.py` | All | Game runner executing agent.processing() at frame rate |
                                                                                           | Evaluation Script | `eval.py` | All | Script for testing agent win rates and performance metrics |
                                                                                           | Training Loop | `train.py` | All | Supervised learning from dataset with loss optimization |
                                                                                           | Sequence Dataset | `dataset.py` | All | SequenceDataset class for batching game state sequences |
                                                                                           | Model Serialization | `src/myai_model.keras` | File | Pretrained model weights in Keras format |
                                                                                           | Dependencies | `requirements.txt` | All | torch, numpy, opencv-python, scikit-learn, pandas, matplotlib, tqdm |
                                                                                           | Game Engine Integration | `FightingICE-master/`, `pyfftg_src/` | - | FightingICE engine (Java) + Python bindings |

                                                                                           ## Recruiter Value

                                                                                           This project showcases:

                                                                                           1. **Modern Deep Learning Architecture**: Design and implementation of multi-branch CNNs for fusion of heterogeneous game state inputs (visual + sequential action history)
                                                                                           2. **Game AI Expertise**: End-to-end system for converting raw game observations into real-time agent decisions, demonstrating understanding of game mechanics, policy learning, and agent-environment loops
                                                                                           3. **Reinforcement-Learning-Style Thinking**: Memory-augmented agent with experience replay, environment interaction patterns, and reward-based action optimization (RL-inspired, not full DRL framework)
                                                                                           4. **Java-Python Integration**: Bridging game engine (Java) and ML pipeline (Python) via bindings and IPC
                                                                                           5. **Full-Stack Project Execution**: From feature engineering → model training → agent deployment → performance evaluation
                                                                                           6. **Research Communication**: Clear documentation of approach and results (FightingICE paper included)

                                                                                           **Ideal for roles**: Game AI Engineer, ML/CV Engineer, Reinforcement Learning Engineer, AI Research Engineer, Game Developer with ML

                                                                                           ## Future Improvements

                                                                                           - **Self-Play Training**: Implement agent vs. agent training loop for emergent strategy learning
                                                                                           - **Advanced RL Frameworks**: Integration with Stable-Baselines3 or Ray RLlib for formal DDPG/PPO training
                                                                                           - **Adversarial Generalization**: Curriculum learning against progressively stronger opponents
                                                                                           - **Multi-Agent Scenarios**: Cooperative or competitive agents in team-based fighting scenarios
                                                                                           - **Visualization & Analytics**: Heatmaps of agent decision regions, attention maps for interpretability
                                                                                           - **Hardware Optimization**: GPU acceleration for batch inference, model quantization for edge deployment
                                                                                           - **Transfer Learning**: Fine-tune pretrained models on different fighting game variants
                                                                                           - **Custom Reward Functions**: Experiment with shaping rewards (damage dealt, time survived, move diversity)
                                                                                           - **Online Learning**: Update model weights during gameplay (continual learning)

                                                                                           ---

                                                                                           **Repository Link**: https://github.com/machackgo/Fighting_ICE_Using_CNN
                                                                                           **Created by**: [machackgo](https://github.com/machackgo)
                                                                                           **License**: MIT
