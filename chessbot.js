/**
 * ============================================================================
 * WebCHESS - Autonomous Chess Engine
 * ============================================================================
 * Copyright (c) 2026 GlzzJHN 
 * Contact: Glzzjhn@gmail.com
 * Origin: Developed by a 2nd-year Computer Engineering student, Philippines
 * 
 * DESCRIPTION:
 * This system features a custom-built, scratch-implemented neural network and 
 * positional evaluation logic, engineered without reliance on external deep 
 * learning frameworks. The engine improves dynamically via self-play and utilizes 
 * a Supervised Learning mode via Stockfish.js to analyze and internalize 
 * high-level positional concepts.
 * 
 * ARCHITECTURE & DEPENDENCIES:
 * To maximize focus on the low-level AI logic, standard game mechanics 
 * (move validation, check/mate detection, and board state) are abstracted 
 * and handled by the Chess.js library. 
 * 
 * MATHEMATICAL FOUNDATIONS:
 * The core learning mechanism utilizes standard mathematical models for 
 * feedforward propagation and gradient descent/backpropagation. 
 * Reference: https://en.wikipedia.org/wiki/Backpropagation
 * 
 * ACKNOWLEDGMENTS:
 * - Engine & Neural Architecture: Built entirely from scratch by GlzzJHN.
 * - Game Logic Validation: Chess.js (https://github.com/jhlywa/chess.js).
 * - Supervised Training Reference: Stockfish.js (https://github.com/niklasf/stockfish.js).
 * - Development Tools: Generative AI was utilized as a productivity tool to 
 *   accelerate the development of the UI components and standard boilerplate 
 *   functions, ensuring mental bandwidth was reserved for core algorithmic logic.
 * 
 * DISCLAIMER:
 * This codebase is provided as-is for educational and portfolio demonstration 
 * purposes. The author assumes no liability for consequences arising from its use.
 * ============================================================================
 */
const sleep = function(milliseconds) {
  return new Promise(function(resolve) {
    setTimeout(resolve, milliseconds);
  });
};

class NeuralNetwork {
  constructor(layerSizes) {
    this.layerSizes = layerSizes;
    this.weights = [];
    this.biases = [];
    this.activations = [];
    
    for (let layerIndex = 0; layerIndex < layerSizes.length - 1; layerIndex++) {
      let layerWeights = [];
      let layerBiases = [];
      
      let currentLayerSize = layerSizes[layerIndex];
      let nextLayerSize = layerSizes[layerIndex + 1];

      for (let neuronIndex = 0; neuronIndex < nextLayerSize; neuronIndex++) {
        let neuronWeights = [];
        for (let inputIndex = 0; inputIndex < currentLayerSize; inputIndex++) {
          neuronWeights.push(Math.random() - 0.5);
        }
        layerWeights.push(neuronWeights);
        layerBiases.push(Math.random() - 0.5);
      }
      this.weights.push(layerWeights);
      this.biases.push(layerBiases);
    }
  }

  // ReLU activation
  relu(inputValue) {
    if (inputValue > 0) {
      return inputValue;
    } else {
      return 0;
    }
  }

  // Synchronous forward pass
  forwardSync(inputArray) {
    this.activations = [];
    this.activations.push(inputArray);
    
    let currentActivations = inputArray;

    for (let layerIndex = 0; layerIndex < this.weights.length; layerIndex++) {
      let nextActivations = [];
      let layerWeights = this.weights[layerIndex];
      let layerBiases = this.biases[layerIndex];

      for (let neuronIndex = 0; neuronIndex < layerWeights.length; neuronIndex++) {
        let activationSum = layerBiases[neuronIndex];
        let neuronWeights = layerWeights[neuronIndex];
        
        for (let inputIndex = 0; inputIndex < neuronWeights.length; inputIndex++) {
          activationSum = activationSum + (neuronWeights[inputIndex] * currentActivations[inputIndex]);
        }
        
        if (layerIndex < this.weights.length - 1) {
          nextActivations.push(this.relu(activationSum));
        } else {
          nextActivations.push(activationSum);
        }
      }
      currentActivations = nextActivations;
      this.activations.push(currentActivations);
    }
    
    return currentActivations;
  }

  // Asynchronous forward pass
  async forward(inputArray, onHighlightCallback) {
    if (onHighlightCallback) {
      onHighlightCallback('nn-forward');
      await sleep(2);
    }
    
    this.activations = [];
    this.activations.push(inputArray);
    
    let currentActivations = inputArray;

    if (onHighlightCallback) {
      onHighlightCallback('nn-for-loop');
      await sleep(2);
    }
    
    for (let layerIndex = 0; layerIndex < this.weights.length; layerIndex++) {
      let nextActivations = [];
      let layerWeights = this.weights[layerIndex];
      let layerBiases = this.biases[layerIndex];

      for (let neuronIndex = 0; neuronIndex < layerWeights.length; neuronIndex++) {
        let activationSum = layerBiases[neuronIndex];
        let neuronWeights = layerWeights[neuronIndex];
        
        for (let inputIndex = 0; inputIndex < neuronWeights.length; inputIndex++) {
          activationSum = activationSum + (neuronWeights[inputIndex] * currentActivations[inputIndex]);
        }
        
        if (layerIndex < this.weights.length - 1) {
          nextActivations.push(this.relu(activationSum));
        } else {
          nextActivations.push(activationSum);
        }
      }
      currentActivations = nextActivations;
      this.activations.push(currentActivations);
    }
    
    return currentActivations;
  }

  // Backpropagate error
  backpropagate(targetOutput, learningRate) {
    let totalLayers = this.weights.length;
    
    let finalOutputActivation = this.activations[totalLayers][0];
    let outputError = targetOutput - finalOutputActivation;
    
    let allLayerErrors = [];
    allLayerErrors[totalLayers - 1] = [outputError];
    
    for (let layerIndex = totalLayers - 2; layerIndex >= 0; layerIndex--) {
      let nextLayerWeights = this.weights[layerIndex + 1];
      let nextLayerErrors = allLayerErrors[layerIndex + 1];
      
      let currentLayerSize = this.weights[layerIndex].length;
      let currentLayerErrors = [];
      
      for (let neuronIndex = 0; neuronIndex < currentLayerSize; neuronIndex++) {
        let errorAccumulator = 0;
        
        for (let nextNeuronIndex = 0; nextNeuronIndex < nextLayerWeights.length; nextNeuronIndex++) {
          let weightConnection = nextLayerWeights[nextNeuronIndex][neuronIndex];
          errorAccumulator = errorAccumulator + (weightConnection * nextLayerErrors[nextNeuronIndex]);
        }
        
        let neuronActivation = this.activations[layerIndex + 1][neuronIndex];
        let reluDerivative = 0;
        if (neuronActivation > 0) {
          reluDerivative = 1;
        }
        
        currentLayerErrors.push(errorAccumulator * reluDerivative);
      }
      
      allLayerErrors[layerIndex] = currentLayerErrors;
    }
    
    for (let layerIndex = 0; layerIndex < totalLayers; layerIndex++) {
      let layerWeights = this.weights[layerIndex];
      let layerBiases = this.biases[layerIndex];
      let layerErrors = allLayerErrors[layerIndex];
      let previousActivations = this.activations[layerIndex];
      
      for (let neuronIndex = 0; neuronIndex < layerWeights.length; neuronIndex++) {
        for (let inputIndex = 0; inputIndex < layerWeights[neuronIndex].length; inputIndex++) {
          let weightDelta = learningRate * layerErrors[neuronIndex] * previousActivations[inputIndex];
          layerWeights[neuronIndex][inputIndex] = layerWeights[neuronIndex][inputIndex] + weightDelta;
        }
        
        let biasDelta = learningRate * layerErrors[neuronIndex];
        layerBiases[neuronIndex] = layerBiases[neuronIndex] + biasDelta;
      }
    }
  }
}

class ChessBot {
  constructor() {
    this.brain = new NeuralNetwork([768, 128, 64, 1]); 
    this.matchHistory = [];
    this.replayBuffer = [];
  }

  // Get material score
  getMaterialScore(gameContext) {
    let totalScore = 0;
    const boardState = gameContext.board();
    const pieceValues = { 'p': 100, 'n': 320, 'b': 330, 'r': 500, 'q': 900, 'k': 20000 };
    
    const pawnPST = [
      [ 0,  0,  0,  0,  0,  0,  0,  0],
      [50, 50, 50, 50, 50, 50, 50, 50],
      [10, 10, 20, 30, 30, 20, 10, 10],
      [ 5,  5, 10, 25, 25, 10,  5,  5],
      [ 0,  0,  0, 20, 20,  0,  0,  0],
      [ 5, -5,-10,  0,  0,-10, -5,  5],
      [ 5, 10, 10,-20,-20, 10, 10,  5],
      [ 0,  0,  0,  0,  0,  0,  0,  0]
    ];
    
    const knightPST = [
      [-50,-40,-30,-30,-30,-30,-40,-50],
      [-40,-20,  0,  0,  0,  0,-20,-40],
      [-30,  0, 10, 15, 15, 10,  0,-30],
      [-30,  5, 15, 20, 20, 15,  5,-30],
      [-30,  0, 15, 20, 20, 15,  0,-30],
      [-30,  5, 10, 15, 15, 10,  5,-30],
      [-40,-20,  0,  5,  5,  0,-20,-40],
      [-50,-40,-30,-30,-30,-30,-40,-50]
    ];
    
    const centerPST = [
      [-20,-10,-10,-10,-10,-10,-10,-20],
      [-10,  0,  0,  0,  0,  0,  0,-10],
      [-10,  0,  5, 10, 10,  5,  0,-10],
      [-10,  0, 10, 20, 20, 10,  0,-10],
      [-10,  0, 10, 20, 20, 10,  0,-10],
      [-10,  0,  5, 10, 10,  5,  0,-10],
      [-10,  0,  0,  0,  0,  0,  0,-10],
      [-20,-10,-10,-10,-10,-10,-10,-20]
    ];
    
    for (let rowIndex = 0; rowIndex < 8; rowIndex++) {
      for (let colIndex = 0; colIndex < 8; colIndex++) {
        let piece = boardState[rowIndex][colIndex];
        if (piece !== null) {
          let pieceValue = pieceValues[piece.type];
          
          let rank = piece.color === 'w' ? rowIndex : 7 - rowIndex;
          
          let positionalBonus = 0;
          if (piece.type === 'p') positionalBonus = pawnPST[rank][colIndex];
          else if (piece.type === 'n') positionalBonus = knightPST[rank][colIndex];
          else positionalBonus = centerPST[rank][colIndex];
          
          let finalPieceScore = (pieceValue + positionalBonus) / 100;

          if (piece.color === 'w') {
            totalScore = totalScore + finalPieceScore;
          } else {
            totalScore = totalScore - finalPieceScore;
          }
        }
      }
    }
    return totalScore;
  }

  // Convert board to inputs
  boardToInputs(gameContext) {
    const inputArray = [];
    const board = gameContext.board();
    const pieceTypes = ['p', 'n', 'b', 'r', 'q', 'k'];
    
    for (let rowIndex = 0; rowIndex < 8; rowIndex++) {
      for (let colIndex = 0; colIndex < 8; colIndex++) {
        let piece = board[rowIndex][colIndex];
        
        for (let color of ['w', 'b']) {
          for (let type of pieceTypes) {
            if (piece && piece.color === color && piece.type === type) {
              inputArray.push(1);
            } else {
              inputArray.push(0);
            }
          }
        }
      }
    }
    return inputArray;
  }

  // Evaluate board
  async evaluate(gameContext, onHighlightCallback) {
    if (onHighlightCallback) {
      onHighlightCallback('bot-evaluate-fn');
      await sleep(2);
    }
    const inputArray = this.boardToInputs(gameContext);
    const output = await this.brain.forward(inputArray, onHighlightCallback);
    
    let finalScore = output[0];
    return finalScore;
  }

  // Synchronous evaluate board
  evaluateSync(gameContext) {
    const inputArray = this.boardToInputs(gameContext);
    const output = this.brain.forwardSync(inputArray);
    
    let finalScore = output[0];
    return finalScore;
  }

  // Minimax with Alpha-Beta pruning
  minimax(gameContext, searchDepth, alphaValue, betaValue, isMaximizingPlayer) {
    if (searchDepth === 0 || gameContext.game_over()) {
      return this.evaluateSync(gameContext);
    }

    const availableMoves = gameContext.moves();

    if (isMaximizingPlayer) {
      let maxEvaluation = -Infinity;
      
      for (let stepIndex = 0; stepIndex < availableMoves.length; stepIndex++) {
        const simulationGame = new window.Chess(gameContext.fen());
        simulationGame.move(availableMoves[stepIndex]);
        
        let currentEvaluation = this.minimax(simulationGame, searchDepth - 1, alphaValue, betaValue, false);
        
        if (currentEvaluation > maxEvaluation) {
          maxEvaluation = currentEvaluation;
        }
        if (currentEvaluation > alphaValue) {
          alphaValue = currentEvaluation;
        }
        if (betaValue <= alphaValue) {
          break;
        }
      }
      return maxEvaluation;
    } else {
      let minEvaluation = Infinity;
      
      for (let stepIndex = 0; stepIndex < availableMoves.length; stepIndex++) {
        const simulationGame = new window.Chess(gameContext.fen());
        simulationGame.move(availableMoves[stepIndex]);
        
        let currentEvaluation = this.minimax(simulationGame, searchDepth - 1, alphaValue, betaValue, true);
        
        if (currentEvaluation < minEvaluation) {
          minEvaluation = currentEvaluation;
        }
        if (currentEvaluation < betaValue) {
          betaValue = currentEvaluation;
        }
        if (betaValue <= alphaValue) {
          break;
        }
      }
      return minEvaluation;
    }
  }

  // Learn from match history
  learn(finishedGameContext) {
    let gameReward = 0;
    
    if (finishedGameContext.in_checkmate()) {
      if (finishedGameContext.turn() === 'w') {
        gameReward = -1;
      } else {
        gameReward = 1;
      }
    }
    
    let learningRate = 0.01;
    let discountFactor = 0.95;
    let currentTargetScore = gameReward;
    
    for (let stepIndex = this.matchHistory.length - 1; stepIndex >= 0; stepIndex--) {
      let historyRecord = this.matchHistory[stepIndex];
      
      this.replayBuffer.push({ inputs: historyRecord.boardStateInputs, target: currentTargetScore });
      
      currentTargetScore = currentTargetScore * discountFactor;
    }
    
    let batchSize = Math.min(this.replayBuffer.length, 64);
    for (let batchIndex = 0; batchIndex < batchSize; batchIndex++) {
      let randomSample = this.replayBuffer[Math.floor(Math.random() * this.replayBuffer.length)];
      this.brain.forwardSync(randomSample.inputs);
      this.brain.backpropagate(randomSample.target, learningRate);
    }

    if (this.replayBuffer.length > 5000) {
      this.replayBuffer.splice(0, this.replayBuffer.length - 5000);
    }

    this.matchHistory = [];
  }

  // Make move
  async makeMove(gameContext, onHighlightCallback, supervisedMove) {
    if (onHighlightCallback) {
      onHighlightCallback('bot-makemove');
      await sleep(5);
    }
    
    const availableMoves = gameContext.moves();
    if (availableMoves.length === 0) {
      return null;
    }


    const currentStateInputs = this.boardToInputs(gameContext);
    this.matchHistory.push({
      boardStateInputs: currentStateInputs
    });

    if (supervisedMove) {
      const detailedMoves = gameContext.moves({ verbose: true });
      for (let mIndex = 0; mIndex < detailedMoves.length; mIndex++) {
        let detail = detailedMoves[mIndex];
        let moveUci = detail.from + detail.to + (detail.promotion ? detail.promotion : '');
        
        if (moveUci === supervisedMove) {
          if (onHighlightCallback) onHighlightCallback('bot-evaluate');
          return detail.san; 
        }
      }
    }

    if (Math.random() < 0.1) {
      return availableMoves[Math.floor(Math.random() * availableMoves.length)];
    }

    let bestMove = null;
    let bestScore = gameContext.turn() === 'w' ? -Infinity : Infinity;

    if (onHighlightCallback) {
      onHighlightCallback('bot-for-loop');
      await sleep(5);
    }
    
    for (let stepIndex = 0; stepIndex < availableMoves.length; stepIndex++) {
      const potentialMove = availableMoves[stepIndex];
      
      const simulationGame = new window.Chess(gameContext.fen());
      simulationGame.move(potentialMove);
      
      if (onHighlightCallback) {
        onHighlightCallback('bot-evaluate');
        await sleep(2);
      }
      
      let isNextTurnMaximizing = false;
      if (simulationGame.turn() === 'w') {
        isNextTurnMaximizing = true;
      }
      
      let depthToSearch = onHighlightCallback ? 2 : 1; 
      const predictedScore = this.minimax(simulationGame, depthToSearch, -Infinity, Infinity, isNextTurnMaximizing);

      if (gameContext.turn() === 'w') {
        if (predictedScore > bestScore) {
          bestScore = predictedScore;
          bestMove = potentialMove;
        }
      } else {
        if (predictedScore < bestScore) {
          bestScore = predictedScore;
          bestMove = potentialMove;
        }
      }
    }

    if (bestMove !== null) {
      return bestMove;
    } else {
      return availableMoves[Math.floor(Math.random() * availableMoves.length)];
    }
  }
}

window.ChessBot = ChessBot;