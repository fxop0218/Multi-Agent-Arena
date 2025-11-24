# RL-Arcade: Reinforcement Learning Playground

A web-based platform for training and visualizing Reinforcement Learning agents on classic games. Currently features **Snake AI**.

## Features

- **Interactive Training**: Watch the AI learn in real-time.
- **Neural Network Visualization**: See the "brain" of the AI (Input, Hidden Layers, Output) as it plays.
- **Model Management**: Save, load, and delete trained models.
- **Performance Comparison**: Compare the learning curves of different models on a single graph.
- **Advanced Configuration**: Tweak hyperparameters like Learning Rate, Gamma, and Hidden Layer size on the fly.
- **Educational Tooltips**: Learn about RL concepts directly in the UI.

## Tech Stack

- **Backend**: Python, FastAPI, PyTorch, Pygame
- **Frontend**: React, Vite, Chart.js

## Setup & Running

### Backend

1. Navigate to the `backend` directory:
   ```bash
   cd backend
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the server:
   ```bash
   python -m uvicorn main:app --reload
   ```
   The API will be available at `http://localhost:8000`.

### Frontend

1. Navigate to the `frontend` directory:
   ```bash
   cd frontend
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Run the development server:
   ```bash
   npm run dev
   ```
   Open your browser at `http://localhost:5173`.

## Usage

1. **Start Training**: Click "Start Training" to begin a new session.
2. **Customize**: Use the panel to adjust speed and hyperparameters.
3. **Save**: Enter a name and click "Save" to persist your model.
4. **Compare**: Select multiple saved models and click "Compare" to see their performance graphs.
5. **Reset**: Click "New Training" to start fresh.

## License

MIT
