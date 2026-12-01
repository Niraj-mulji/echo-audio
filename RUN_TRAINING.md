# How to Run Training Script in Background

This guide shows you how to run the training script so it continues even if you disconnect from SSH/VSCode.

## Option 1: Using tmux (Recommended)

tmux allows you to run the script in a persistent session that survives disconnections.

### Steps:

```bash
# 1. Install tmux (if not already installed)
sudo apt-get update
sudo apt-get install tmux

# 2. Navigate to your project directory
cd ~/path/to/echo-audio

# 3. Start a new tmux session named "training"
tmux new -s training

# 4. Activate your virtual environment
source .venv/bin/activate

# 5. Run the training script
python train_urbansound.py

# 6. DETACH from tmux (training continues in background)
# Press: Ctrl+B, then press D

# 7. You can now safely close VSCode/SSH
# The training will continue running!
```

### To check on training later:

```bash
# Reconnect to the tmux session
tmux attach -s training

# View all tmux sessions
tmux ls

# Kill the session when training is done
tmux kill-session -t training
```

## Option 2: Using screen

Similar to tmux but simpler.

```bash
# 1. Install screen
sudo apt-get install screen

# 2. Start a screen session
screen -S training

# 3. Run your script
cd ~/path/to/echo-audio
source .venv/bin/activate
python train_urbansound.py

# 4. Detach from screen
# Press: Ctrl+A, then press D

# 5. Reattach later
screen -r training
```

## Option 3: Using nohup (Simplest)

Runs the script in background and saves output to a file.

```bash
# Navigate to project directory
cd ~/path/to/echo-audio

# Activate venv and run with nohup
source .venv/bin/activate
nohup python train_urbansound.py > training_output.log 2>&1 &

# Check if it's running
ps aux | grep train_urbansound

# View the output in real-time
tail -f training_output.log

# Stop the process (if needed)
# Find process ID: ps aux | grep train_urbansound
# Kill it: kill <PID>
```

## Monitoring Progress

While training is running:

### Check logs:
```bash
# View training progress
tail -f logs/training_log.csv

# View real-time output (if using nohup)
tail -f training_output.log
```

### Check if script is still running:
```bash
ps aux | grep train_urbansound
```

### Check GPU/CPU usage:
```bash
# CPU usage
htop

# Or simpler
top
```

## What Gets Saved

After training completes, you'll have:

```
checkpoints/
  └── best_model.h5          # Best model during training

logs/
  └── training_log.csv       # Training metrics per epoch

models/
  └── urbansound_classifier.keras  # Final model

deployment_package/
  ├── model.keras            # Model for deployment
  ├── class_mapping.json     # Class labels
  ├── extractor_config.json  # Audio processing config
  └── inference.py           # Ready-to-use inference script
```

## Estimated Time

- **CPU Training**: ~1.5-2 hours for 30 epochs
- **With GPU**: ~30-60 minutes

## Troubleshooting

### If training fails:
```bash
# Check error in log
cat training_output.log

# Or check training log
tail logs/training_log.csv
```

### If you get "permission denied":
```bash
chmod +x train_urbansound.py
```

### If dependencies missing:
```bash
pip install librosa soundfile tensorflow scikit-learn matplotlib seaborn tqdm
```

## Recommended Workflow

1. **Start training in tmux**:
   ```bash
   tmux new -s training
   source .venv/bin/activate
   python train_urbansound.py
   # Press Ctrl+B then D to detach
   ```

2. **Check progress anytime**:
   ```bash
   tmux attach -s training
   # See the training output
   # Press Ctrl+B then D to detach again
   ```

3. **When training completes**, the deployment package will be ready in `deployment_package/`

4. **Clean up**:
   ```bash
   tmux kill-session -t training
   ```

## Notes

- The script automatically uses CPU (no GPU errors)
- Progress is saved every epoch
- Best model is automatically saved
- You can safely disconnect VSCode/SSH at any time
- Training will continue in the tmux/screen session
