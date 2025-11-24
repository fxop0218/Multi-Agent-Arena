from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import threading
import time
import asyncio
import os
import json
import glob
import shutil
from typing import List, Optional, Dict

from game_env import SnakeGameAI, Point
from agent import Agent

app = FastAPI()

origins = [
    "http://localhost:5173",
    "http://localhost:3000",
    "*"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global State
class TrainingState:
    def __init__(self):
        self.is_training = False
        self.scores = []
        self.mean_scores = []
        self.total_score = 0
        self.record = 0
        self.agent = None
        self.game = None
        self.latest_game_state = {}
        self.lock = threading.Lock()

state = TrainingState()

# Global Config
config = {
    "lr": 0.001,
    "gamma": 0.9,
    "batch_size": 1000,
    "hidden_size": 256,
    "speed": 0  # 0 means max speed (no sleep), > 0 means sleep time in seconds
}

def train_loop():
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    
    # Initialize agent with current config
    agent = Agent(
        lr=config["lr"], 
        gamma=config["gamma"], 
        batch_size=config["batch_size"],
        hidden_size=config["hidden_size"]
    )
    
    # If we have a loaded agent in state (from load_model), use its weights if compatible
    with state.lock:
        if state.agent and state.agent.hidden_size == config["hidden_size"]:
             # Transfer weights if architecture matches
             agent.model.load_state_dict(state.agent.model.state_dict())
             agent.n_games = state.agent.n_games
             # Also restore stats if continuing
             plot_scores = state.scores.copy()
             plot_mean_scores = state.mean_scores.copy()
             record = state.record
             if len(plot_scores) > 0:
                 total_score = plot_mean_scores[-1] * len(plot_scores)

    game = SnakeGameAI()
    
    # Update global state references
    with state.lock:
        state.agent = agent
        state.game = game
        # Don't reset record/scores if we are continuing, but if it's a fresh start (implied by empty state.agent usually, but here we just rely on the logic above)
        # Actually, let's trust the logic above: if we transferred, we keep them. If not, we reset.
        if not (state.agent and state.agent.hidden_size == config["hidden_size"]):
             state.record = 0
             state.scores = []
             state.mean_scores = []
    
    while state.is_training:
        # get old state
        state_old = agent.get_state(game)

        # get move
        final_move = agent.get_action(state_old)

        # perform move and get new state
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)

        # train short memory
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # remember
        agent.remember(state_old, final_move, reward, state_new, done)

        # Update latest game state for frontend visualization
        with state.lock:
            state.latest_game_state = {
                "snake": [{"x": p.x, "y": p.y} for p in game.snake],
                "food": {"x": game.food.x, "y": game.food.y},
                "score": score,
                "record": record,
                "games": agent.n_games,
                "neural_activity": {
                    "input": state_old.tolist() if hasattr(state_old, 'tolist') else state_old,
                    "hidden": agent.last_hidden,
                    "output": agent.last_prediction
                }
            }

        if done:
            # train long memory, plot result
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                # Auto-save best model for this run (optional, maybe just keep in memory or overwrite 'best.pth')
                # agent.save('best_model.pth') 

            print('Game', agent.n_games, 'Score', score, 'Record', record)

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            
            with state.lock:
                state.scores = plot_scores
                state.mean_scores = plot_mean_scores
                state.record = record

        # Control speed
        if config["speed"] > 0:
            time.sleep(config["speed"])

@app.get("/")
def read_root():
    return {"message": "Snake AI Backend is running"}

@app.post("/train/start")
def start_training(background_tasks: BackgroundTasks):
    if state.is_training:
        return {"status": "already_training"}
    
    state.is_training = True
    background_tasks.add_task(train_loop)
    return {"status": "started"}

@app.post("/train/stop")
def stop_training():
    state.is_training = False
    return {"status": "stopped"}

@app.post("/train/reset")
def reset_training():
    state.is_training = False
    
    # Create new agent with current config
    new_agent = Agent(
        lr=config["lr"], 
        gamma=config["gamma"], 
        batch_size=config["batch_size"],
        hidden_size=config["hidden_size"]
    )
    
    new_game = SnakeGameAI()
    
    with state.lock:
        state.agent = new_agent
        state.game = new_game
        state.scores = []
        state.mean_scores = []
        state.record = 0
        state.latest_game_state = {
            "snake": [{"x": p.x, "y": p.y} for p in new_game.snake],
            "food": {"x": new_game.food.x, "y": new_game.food.y},
            "score": 0,
            "record": 0,
            "games": 0
        }
        
    return {"status": "reset"}

@app.get("/stats")
def get_stats():
    with state.lock:
        return {
            "scores": state.scores,
            "mean_scores": state.mean_scores,
            "record": state.record,
            "games": len(state.scores)
        }

@app.get("/game_state")
def get_game_state():
    with state.lock:
        return state.latest_game_state

class Hyperparameters(BaseModel):
    lr: float
    gamma: float
    batch_size: int
    hidden_size: int
    speed: float

@app.post("/config")
def set_config(params: Hyperparameters):
    config["lr"] = params.lr
    config["gamma"] = params.gamma
    config["batch_size"] = params.batch_size
    config["hidden_size"] = params.hidden_size
    config["speed"] = params.speed
    return {"status": "updated", "params": params}

# --- Model Management ---

MODEL_DIR = "./model"
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

class SaveModelRequest(BaseModel):
    name: str

class LoadModelRequest(BaseModel):
    name: str

class DeleteModelRequest(BaseModel):
    name: str

class ComparisonRequest(BaseModel):
    model_names: List[str]

@app.post("/models/save")
def save_model(req: SaveModelRequest):
    with state.lock:
        if not state.agent:
            raise HTTPException(status_code=400, detail="No active agent to save")
        
        # Save weights
        model_filename = f"model_{req.name}.pth"
        state.agent.save(model_filename)
        
        # Save metadata
        meta_filename = f"meta_{req.name}.json"
        metadata = {
            "name": req.name,
            "config": config,
            "stats": {
                "scores": state.scores,
                "mean_scores": state.mean_scores,
                "record": state.record,
                "games": len(state.scores)
            },
            "timestamp": time.time()
        }
        
        with open(os.path.join(MODEL_DIR, meta_filename), 'w') as f:
            json.dump(metadata, f)
            
    return {"status": "saved", "name": req.name}

@app.get("/models")
def list_models():
    models = []
    meta_files = glob.glob(os.path.join(MODEL_DIR, "meta_*.json"))
    for meta_file in meta_files:
        try:
            with open(meta_file, 'r') as f:
                data = json.load(f)
                models.append(data)
        except Exception as e:
            print(f"Error reading {meta_file}: {e}")
    return models

@app.post("/models/load")
def load_model(req: LoadModelRequest):
    meta_filename = f"meta_{req.name}.json"
    model_filename = f"model_{req.name}.pth"
    
    meta_path = os.path.join(MODEL_DIR, meta_filename)
    if not os.path.exists(meta_path):
        raise HTTPException(status_code=404, detail="Model not found")
        
    with open(meta_path, 'r') as f:
        metadata = json.load(f)
        
    # Update config
    loaded_config = metadata["config"]
    config.update(loaded_config)
    
    # Initialize agent with loaded config
    new_agent = Agent(
        lr=config["lr"], 
        gamma=config["gamma"], 
        batch_size=config["batch_size"], 
        hidden_size=config["hidden_size"]
    )
    
    # Load weights
    new_agent.load(model_filename)
    new_agent.n_games = metadata["stats"]["games"]
    
    # Update global state
    with state.lock:
        state.agent = new_agent
        state.scores = metadata["stats"]["scores"]
        state.mean_scores = metadata["stats"]["mean_scores"]
        state.record = metadata["stats"]["record"]
        # If game is running, it will pick up the new agent in the next loop iteration if we were careful, 
        # but since train_loop has its own local 'agent' variable, we need to stop training first or signal it.
        # For simplicity, we assume the user stops training before loading. 
        # If training is running, the loop won't pick up this new agent object instantly because it holds a local reference.
        # We should probably enforce stop training before load.
        
    return {"status": "loaded", "config": config, "stats": metadata["stats"]}

@app.post("/models/delete")
def delete_model(req: DeleteModelRequest):
    meta_filename = f"meta_{req.name}.json"
    model_filename = f"model_{req.name}.pth"
    
    try:
        os.remove(os.path.join(MODEL_DIR, meta_filename))
        os.remove(os.path.join(MODEL_DIR, model_filename))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Model file not found")
        
    return {"status": "deleted", "name": req.name}

@app.post("/comparison")
def get_comparison_data(req: ComparisonRequest):
    data = []
    for name in req.model_names:
        meta_filename = f"meta_{name}.json"
        meta_path = os.path.join(MODEL_DIR, meta_filename)
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                metadata = json.load(f)
                data.append({
                    "name": name,
                    "mean_scores": metadata["stats"]["mean_scores"]
                })
    return data
