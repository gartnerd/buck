// SPDX-License-Identifier: GPL-3.0-only

const tf = require('@tensorflow/tfjs');
const fs = require('fs');
const path = require('path');
const BuckHeuristics = require('./buck_heuristics');
const { TRUMP_CARDS, getLeadingPlay } = require('./buck_card_rules');
const { getPartnerOdds, scoreOpeningPlay } = require('./buck_opening');

function loadModel(directory) {
  return tf.loadLayersModel({
    async load() {
      const modelJSON = JSON.parse(await fs.promises.readFile(path.join(directory, 'model.json'), 'utf8'));
      return tf.io.getModelArtifactsForJSON(modelJSON, async manifest => {
        const files = manifest.flatMap(group => group.paths);
        const weights = Buffer.concat(await Promise.all(files.map(file => fs.promises.readFile(path.join(directory, file)))));
        const data = weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength);
        return [manifest.flatMap(group => group.weights), data];
      });
    }
  });
}

function saveModel(model, directory) {
  return model.save(tf.io.withSaveHandler(async artifacts => {
    const { weightSpecs, weightData, ...modelJSON } = artifacts;
    const weightsFile = 'weights.bin';
    modelJSON.weightsManifest = [{ paths: [weightsFile], weights: weightSpecs }];

    await fs.promises.mkdir(directory, { recursive: true });
    const buffers = [].concat(weightData).map(data => Buffer.from(data));
    await fs.promises.writeFile(path.join(directory, weightsFile), Buffer.concat(buffers));
    await fs.promises.writeFile(path.join(directory, 'model.json'), JSON.stringify(modelJSON));
    return { modelArtifactsInfo: tf.io.getModelArtifactsInfoForJSON(artifacts) };
  }));
}

/**
 * Enhanced Buck Neural AI - Phase 2 Improvements
 * - Improved hyperparameters after 20k games
 * - Better exploration-exploitation balance
 * - Learning rate scheduling
 * - Enhanced diagnostics
 */

class EnhancedBuckNeuralAI {
  constructor() {
    this.model = null;
    this.targetModel = null;
    this.soloModel = null;
    this.experienceBuffer = [];
    this.maxBufferSize = 10000;
    this.minBufferSize = 500;
    this.batchSize = 64;
    this.gamma = 0.95;
    
    // Adjusted for post-training fine-tuning
    this.epsilon = 0.3; // Higher exploration after 20k games
    this.epsilonMin = 0.05; // Maintain some exploration
    this.epsilonDecay = 0.9995; // Slower decay
    
    // Learning rate scheduling
    this.initialLearningRate = 0.0005;
    this.learningRate = 0.0005;
    this.minLearningRate = 0.0001;
    
    this.updateTargetEvery = 100;
    this.gamesPlayed = 0;
    this.modelPath = path.join(__dirname, 'models', 'enhanced_buck_ai');
    this.soloModelPath = path.join(__dirname, 'models', 'enhanced_solo_ai');
    
    this.cardToIndex = this.createCardEncoding();
    this.indexToCard = Object.fromEntries(
      Object.entries(this.cardToIndex).map(([k, v]) => [v, k])
    );
    
    this.TRUMP_CARDS = TRUMP_CARDS;
    
    this.stats = {
      gamesPlayed: 0,
      roundsPlayed: 0,
      avgReward: 0,
      totalReward: 0,
      soloDecisions: { play: 0, announce: 0, playWins: 0, announceWins: 0 },
      metrics: {
        winRate: [],
        avgStars: [],
        thresholdReach: [],
        twoStarRate: []
      },
      recentLosses: [],
      thresholdCrossings: { gained: 0, missed: 0 }
    };
    
    this._saving = false;
    this.heuristics = new BuckHeuristics();
    this.useHeuristics = true;
    this.heuristicInfluence = 0.5;
    this.diagnosticMode = false; // Set to true for detailed Q-value logging
    // Note: initialize() must be called explicitly after construction
  }

  createCardEncoding() {
    const cards = [
      'QC', 'QS', 'QH', 'QD', 'JC', 'JS', 'JH', 'JD', 
      'AD', 'TD', 'KD', '9D', '8D', '7D',
      'AC', 'KC', 'TC', '9C', '8C', '7C',
      'AS', 'KS', 'TS', '9S', '8S', '7S',
      'AH', 'KH', 'TH', '9H', '8H', '7H'
    ];
    
    const encoding = {};
    cards.forEach((card, idx) => {
      encoding[card] = idx;
    });
    return encoding;
  }

  async initialize() {
    console.log('Initializing Enhanced Buck Neural AI (Phase 2)...');
    
    const modelsExist = await this.loadModels();
    
    if (!modelsExist) {
      console.log('Creating new enhanced neural networks...');
      this.model = this.createMainModel();
      this.targetModel = this.createMainModel();
      this.soloModel = this.createSoloModel();
      await this.syncTargetModel();
    }
    
    console.log('Enhanced Buck Neural AI initialized');
    console.log(`  State size: ${this.getStateSize()} features`);
    console.log(`  Epsilon: ${this.epsilon.toFixed(4)}`);
    console.log(`  Learning rate: ${this.learningRate.toFixed(6)}`);
    console.log(`  Games played: ${this.gamesPlayed}`);
  }

  createMainModel() {
    const model = tf.sequential();
    
    // Enhanced architecture with more capacity
    model.add(tf.layers.dense({
      inputShape: [this.getStateSize()],
      units: 384,
      activation: 'relu',
      kernelInitializer: 'heNormal',
      kernelRegularizer: tf.regularizers.l2({ l2: 0.0001 })
    }));
    
    model.add(tf.layers.dropout({ rate: 0.2 }));
    
    model.add(tf.layers.dense({
      units: 192,
      activation: 'relu',
      kernelInitializer: 'heNormal',
      kernelRegularizer: tf.regularizers.l2({ l2: 0.0001 })
    }));
    
    model.add(tf.layers.dropout({ rate: 0.2 }));
    
    model.add(tf.layers.dense({
      units: 96,
      activation: 'relu',
      kernelInitializer: 'heNormal'
    }));
    
    model.add(tf.layers.dense({
      units: 32,
      activation: 'linear'
    }));
    
    model.compile({
      optimizer: tf.train.adam(this.learningRate),
      loss: 'meanSquaredError',
      metrics: ['mae']
    });
    
    return model;
  }

  createSoloModel() {
    const model = tf.sequential();
    
    model.add(tf.layers.dense({
      inputShape: [50],
      units: 64,
      activation: 'relu',
      kernelInitializer: 'heNormal'
    }));
    
    model.add(tf.layers.dropout({ rate: 0.3 }));
    
    model.add(tf.layers.dense({
      units: 32,
      activation: 'relu',
      kernelInitializer: 'heNormal'
    }));
    
    model.add(tf.layers.dense({
      units: 1,
      activation: 'sigmoid'
    }));
    
    model.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'binaryCrossentropy',
      metrics: ['accuracy']
    });
    
    return model;
  }

  getStateSize() {
    return (
      32 +    // My hand (binary for each card)
      128 +   // Current trick cards (4 positions Ã— 32 cards)
      32 +    // All played cards count
      4 +     // Current round points (4 players)
      4 +     // Total stars (4 players)
      4 +     // Partnership encoding
      8 +     // Position/turn info
      4 +     // Trick number, cards remaining
      10 +    // Additional context (solo, endgame, etc.)
      16 +    // Void suit tracking (4 players Ã— 4 suits)
      4 +     // Point differential from thresholds
      8 +     // Hand composition details
      4 +     // Trick-specific context
      4 +     // Critical threshold distances - NEW
      4       // Trick-leading context - NEW
    );
    // Total: 266 features (enhanced from 258)
  }

  encodeState(gameState, playerId, partnerOdds = getPartnerOdds(gameState, playerId)) {
    const features = [];
    const player = gameState.players[playerId];
    
    // 1. My hand (32 binary features)
    for (let i = 0; i < 32; i++) {
      const card = this.indexToCard[i];
      features.push(player.hand.includes(card) ? 1 : 0);
    }
    
    // 2. Current trick cards (128 features)
    const currentTrick = gameState.currentTrick || [];
    const leadingPlayer = getLeadingPlay(currentTrick)?.playerId;
    for (let pos = 0; pos < 4; pos++) {
      if (pos < currentTrick.length) {
        const card = currentTrick[pos].card;
        const cardIdx = this.cardToIndex[card];
        for (let i = 0; i < 32; i++) {
          features.push(i === cardIdx ? 1 : 0);
        }
      } else {
        for (let i = 0; i < 32; i++) {
          features.push(0);
        }
      }
    }
    
    // 3. All played cards (32 features)
    const playedCounts = new Array(32).fill(0);
    (gameState.playedCards || []).forEach(card => {
      const idx = this.cardToIndex[card];
      if (idx !== undefined) playedCounts[idx] = 1;
    });
    features.push(...playedCounts);
    
    // 4. Current round points (4 features)
    for (let pid = 1; pid <= 4; pid++) {
      features.push((gameState.roundPoints[pid] || 0) / 120);
    }
    
    // 5. Total stars (4 features)
    for (let pid = 1; pid <= 4; pid++) {
      features.push((gameState.players[pid].stars || 0) / 10);
    }
    
    // 6. Partnership encoding (4 features)
    for (let pid = 1; pid <= 4; pid++) {
      if (pid === playerId) features.push(1);
      else features.push((partnerOdds[pid] ?? 0) * 0.5);
    }
    
    // 7. Position/turn info (8 features)
    features.push(playerId / 4);
    features.push((gameState.currentTurn || playerId) / 4);
    features.push((gameState.currentDealer || 1) / 4);
    features.push((gameState.currentTrick || []).length / 4);
    const myPosition = this.getPlayPosition(gameState, playerId);
    features.push(myPosition / 4);
    features.push(this.isLeading(gameState, playerId) ? 1 : 0);
    features.push(this.isLastToPlay(gameState, playerId) ? 1 : 0);
    features.push(leadingPlayer === playerId ? 1 : 0);
    
    // 8. Trick number and cards remaining (4 features)
    features.push((gameState.trickHistory || []).length / 8);
    features.push(player.hand.length / 8);
    const avgCards = Object.values(gameState.players)
      .reduce((sum, p) => sum + p.hand.length, 0) / 4;
    features.push(avgCards / 8);
    features.push((8 - (gameState.trickHistory || []).length) / 8);
    
    // 9. Additional context (10 features)
    features.push(gameState.soloPlayer === playerId ? 1 : 0);
    features.push(gameState.soloPlayer !== null ? 1 : 0);
    features.push(gameState.soloAnnounced ? 1 : 0);
    features.push(gameState.soloPartnerFound ? 1 : 0);
    features.push(gameState.endgameActive ? 1 : 0);
    features.push(this.hasBlackQueen(player.hand, 'QC') ? 1 : 0);
    features.push(this.hasBlackQueen(player.hand, 'QS') ? 1 : 0);
    const partnershipPoints = (gameState.roundPoints[playerId] || 0)
      + Object.entries(partnerOdds).reduce((sum, [id, probability]) =>
        sum + probability * (gameState.roundPoints[id] || 0), 0);
    features.push(partnershipPoints / 120);
    const opponentPoints = 120 - partnershipPoints;
    features.push(opponentPoints / 120);
    features.push(this.getTrickValue(gameState.currentTrick || []) / 30);
    
    // 10. Void suit tracking (16 features)
    const suits = ['C', 'S', 'H', 'TRUMP'];
    for (let pid = 1; pid <= 4; pid++) {
      for (const suit of suits) {
        const voids = (gameState.playerVoids && gameState.playerVoids[pid]) || [];
        const isVoid = voids.includes(suit) ? 1 : 0;
        features.push(isVoid);
      }
    }
    
    // 11. Point differential from thresholds (4 features)
    const oppPartnership = 120 - partnershipPoints;
    features.push((partnershipPoints - 60) / 60);
    features.push((partnershipPoints - 90) / 60);
    features.push((oppPartnership - 60) / 60);
    features.push((oppPartnership - 90) / 60);
    
    // 12. Hand composition (8 features)
    let trumpCount = 0, highTrump = 0, aces = 0, tens = 0;
    let clubCount = 0, spadeCount = 0, heartCount = 0;
    player.hand.forEach(card => {
      if (this.isTrumpCard(card)) {
        trumpCount++;
        if (card[0] === 'Q' || card[0] === 'J') highTrump++;
      }
      if (card[0] === 'A') aces++;
      if (card[0] === 'T') tens++;
      const suit = card[1];
      if (suit === 'C' && !this.isTrumpCard(card)) clubCount++;
      if (suit === 'S' && !this.isTrumpCard(card)) spadeCount++;
      if (suit === 'H') heartCount++;
    });
    features.push(trumpCount / 14);
    features.push(highTrump / 8);
    features.push(aces / 4);
    features.push(tens / 4);
    features.push(clubCount / 6);
    features.push(spadeCount / 6);
    features.push(heartCount / 6);
    features.push(Math.max(clubCount, spadeCount, heartCount) / 6);
    
    // 13. Trick-specific context (4 features)
    const trickValue = this.getTrickValue(gameState.currentTrick || []);
    const trickPosition = (gameState.currentTrick || []).length;
    const partnerWinning = partnerOdds[leadingPlayer] ?? 0;
    const tricksRemaining = 8 - (gameState.trickHistory || []).length;
    features.push(trickValue / 30);
    features.push(trickPosition / 4);
    features.push(partnerWinning);
    features.push(tricksRemaining / 8);
    
    // 14. Critical threshold distances (4 features) - NEW
    const dist60 = Math.max(0, 60 - partnershipPoints) / 60;
    const dist90 = Math.max(0, 90 - partnershipPoints) / 60;
    const oppDist60 = Math.max(0, 60 - opponentPoints) / 60;
    const oppDist90 = Math.max(0, 90 - opponentPoints) / 60;
    features.push(dist60);
    features.push(dist90);
    features.push(oppDist60);
    features.push(oppDist90);
    
    // 15. Trick-leading context (4 features) - NEW
    const amLeading = (gameState.currentTrick || []).length === 0 ? 1 : 0;
    const trickSize = (gameState.currentTrick || []).length / 4;
    const ledSuit = currentTrick.length > 0 ? this.getCardSuit(currentTrick[0].card) : null;
    const canStillFollow = ledSuit ? (this.hasCardsOfLedSuit(player.hand, ledSuit) ? 1 : 0) : 1;
    const partnerAlreadyPlayed = currentTrick.reduce((sum, play) => sum + (partnerOdds[play.playerId] ?? 0), 0);
    features.push(amLeading);
    features.push(trickSize);
    features.push(canStillFollow);
    features.push(partnerAlreadyPlayed);
    
    return features;
  }

  // Helper methods
  isTrumpCard(card) {
    return this.TRUMP_CARDS.includes(card);
  }

  getCardSuit(card) {
    if (this.isTrumpCard(card)) return 'TRUMP';
    return card[1];
  }

  hasCardsOfLedSuit(hand, ledSuit) {
    return hand.some(card => this.getCardSuit(card) === ledSuit);
  }

  getPartnerId(gameState, playerId) {
    if (gameState.endgameActive && gameState.endgamePartnerships) {
      const team1 = gameState.endgamePartnerships.team1;
      const team2 = gameState.endgamePartnerships.team2;
      if (team1.includes(playerId)) return team1.find(p => p !== playerId);
      if (team2.includes(playerId)) return team2.find(p => p !== playerId);
    }
    
    if (gameState.soloPlayer === playerId && gameState.soloPartnerFound) {
      return gameState.soloPartner;
    }
    
    if (gameState.soloPlayer === playerId) return null;
    if (gameState.soloPartner === playerId) return gameState.soloPlayer;
    
    if (gameState.partnerships) {
      const bq = gameState.partnerships.blackQueens;
      const opp = gameState.partnerships.opposition;
      if (bq && bq.includes(playerId)) return bq.find(p => p !== playerId);
      if (opp && opp.includes(playerId)) return opp.find(p => p !== playerId);
    }
    
    return null;
  }

  getPlayPosition(gameState, playerId) {
    const currentTrick = gameState.currentTrick || [];
    for (let i = 0; i < currentTrick.length; i++) {
      if (currentTrick[i].playerId === playerId) return i;
    }
    return currentTrick.length;
  }

  isLeading(gameState, playerId) {
    const currentTrick = gameState.currentTrick || [];
    return currentTrick.length === 0 && gameState.currentTurn === playerId;
  }

  isLastToPlay(gameState, playerId) {
    const currentTrick = gameState.currentTrick || [];
    return currentTrick.length === 3 && gameState.currentTurn === playerId;
  }

  hasBlackQueen(hand, queen) {
    return hand.includes(queen);
  }

  getPartnershipPoints(gameState, playerId) {
    const partnerId = this.getPartnerId(gameState, playerId);
    let points = gameState.roundPoints[playerId] || 0;
    if (partnerId) points += gameState.roundPoints[partnerId] || 0;
    return points;
  }

  getTrickValue(trick) {
    const CARD_VALUES = { 'A': 11, 'T': 10, 'K': 4, 'Q': 3, 'J': 2 };
    let value = 0;
    trick.forEach(play => {
      value += CARD_VALUES[play.card[0]] || 0;
    });
    return value;
  }

  // Enhanced card selection with optional diagnostics
  async selectCard(gameState, playerId, validCards) {
    const partnerOdds = getPartnerOdds(gameState, playerId);
    const state = this.encodeState(gameState, playerId, partnerOdds);
    const stateTensor = tf.tensor2d([state]);
    
    const qValues = this.model.predict(stateTensor);
    const qArray = await qValues.array();
    stateTensor.dispose();
    qValues.dispose();
    
    // Mask invalid cards
    let maskedQ = qArray[0].map((q, idx) => {
      const card = this.indexToCard[idx];
      return validCards.includes(card) ? q : -Infinity;
    });
    
    // HEURISTIC INTEGRATION: Adjust Q-values based on heuristics
    if (this.useHeuristics) {
      validCards.forEach(card => {
        const idx = this.cardToIndex[card];
        const heuristicScore = this.heuristics.getHeuristicScore(card, gameState, playerId);
        maskedQ[idx] += heuristicScore * this.heuristicInfluence;
      });
    }

    for (const card of validCards) {
      maskedQ[this.cardToIndex[card]] += scoreOpeningPlay(card, gameState, playerId, partnerOdds);
    }
    
    // Diagnostic logging if enabled
    if (this.diagnosticMode) {
      console.log(`\nPlayer ${playerId} Q-values (epsilon=${this.epsilon.toFixed(3)}):`);
      validCards.forEach(card => {
        const idx = this.cardToIndex[card];
        const baseQ = qArray[0][idx];
        const heuristicScore = this.useHeuristics ? 
          this.heuristics.getHeuristicScore(card, gameState, playerId) : 0;
        const finalQ = maskedQ[idx];
        
        if (this.useHeuristics && Math.abs(heuristicScore) > 0.1) {
          console.log(`  ${card}: ${baseQ.toFixed(4)} + ${(heuristicScore * this.heuristicInfluence).toFixed(4)} = ${finalQ.toFixed(4)}`);
        } else {
          console.log(`  ${card}: ${finalQ.toFixed(4)}`);
        }
      });
    }
    
    // Epsilon-greedy exploration
    if (gameState.trainingMode && Math.random() < this.epsilon) {
      const card = validCards[Math.floor(Math.random() * validCards.length)];
      if (this.diagnosticMode) console.log(`  Exploring: ${card}`);
      return card;
    }
    
    const maxQ = Math.max(...maskedQ);
    const bestCardIdx = maskedQ.indexOf(maxQ);
    const card = this.indexToCard[bestCardIdx];
    if (this.diagnosticMode) console.log(`  Exploiting: ${card} (Q=${maxQ.toFixed(4)})`);
    
    return card;
  }


  async decideSolo(hand, gameState, playerId) {
    const features = this.encodeHandForSolo(hand, gameState);
    const inputTensor = tf.tensor2d([features]);
    
    const prediction = this.soloModel.predict(inputTensor);
    const winProbability = (await prediction.array())[0][0];
    
    inputTensor.dispose();
    prediction.dispose();
    
    const decision = winProbability > 0.70 ? 'PLAY_SOLO' : 'ANNOUNCE_SOLO';
    
    if (this.diagnosticMode) {
      console.log(`\nSolo decision for Player ${playerId}:`);
      console.log(`  Win probability: ${(winProbability * 100).toFixed(1)}%`);
      console.log(`  Decision: ${decision}`);
    }
    
    return decision;
  }

  encodeHandForSolo(hand, gameState) {
    const features = [];
    
    let trumpCount = 0, highTrumpCount = 0, aceCount = 0, tenCount = 0, totalPoints = 0;
    const CARD_VALUES = { 'A': 11, 'T': 10, 'K': 4, 'Q': 3, 'J': 2 };
    
    hand.forEach(card => {
      if (this.TRUMP_CARDS.includes(card)) {
        trumpCount++;
        if (card[0] === 'Q' || card[0] === 'J') highTrumpCount++;
      }
      if (card[0] === 'A') aceCount++;
      if (card[0] === 'T') tenCount++;
      totalPoints += CARD_VALUES[card[0]] || 0;
    });
    
    features.push(trumpCount / 14);
    features.push(highTrumpCount / 8);
    features.push(aceCount / 4);
    features.push(tenCount / 4);
    features.push(totalPoints / 120);
    
    for (let i = 0; i < 32; i++) {
      const card = this.indexToCard[i];
      features.push(hand.includes(card) ? 1 : 0);
    }
    
    for (let pid = 1; pid <= 4; pid++) {
      features.push((gameState.players[pid].stars || 0) / 10);
    }
    features.push(gameState.endgameActive ? 1 : 0);
    features.push((gameState.roundNumber || 0) / 20);
    features.push((gameState.currentDealer || 1) / 4);
    
    const suits = { C: 0, S: 0, H: 0, D: 0 };
    hand.forEach(card => {
      if (!this.TRUMP_CARDS.includes(card)) {
        suits[card[1]]++;
      }
    });
    features.push(suits.C / 6);
    features.push(suits.S / 6);
    features.push(suits.H / 6);
    features.push(suits.D / 6);
    features.push(Math.max(...Object.values(suits)) / 6);
    features.push(Math.min(...Object.values(suits)) / 6);
    
    return features;
  }

  storeExperience(experience) {
    this.experienceBuffer.push(experience);
    
    if (this.experienceBuffer.length > this.maxBufferSize) {
      this.experienceBuffer.shift();
    }
  }

  sampleBatch() {
    const recentBias = 0.3;
    const recentCount = Math.floor(this.batchSize * recentBias);
    const randomCount = this.batchSize - recentCount;
    
    const batch = [];
    
    const recentStart = Math.max(0, this.experienceBuffer.length - 1000);
    for (let i = 0; i < recentCount; i++) {
      const idx = recentStart + Math.floor(Math.random() * (this.experienceBuffer.length - recentStart));
      batch.push(this.experienceBuffer[idx]);
    }
    
    for (let i = 0; i < randomCount; i++) {
      const idx = Math.floor(Math.random() * this.experienceBuffer.length);
      batch.push(this.experienceBuffer[idx]);
    }
    
    return batch;
  }

  async train() {
    if (this.experienceBuffer.length < this.minBufferSize) {
      return null;
    }
    
    const batch = this.sampleBatch();
    const states = [];
    const targets = [];
    
    for (const exp of batch) {
      const { state, action, reward, nextState, done } = exp;
      
      states.push(state);
      
      const stateTensor = tf.tensor2d([state]);
      const currentQ = await this.model.predict(stateTensor).array();
      stateTensor.dispose();
      
      const target = currentQ[0];
      const actionIdx = this.cardToIndex[action];
      
      if (done) {
        target[actionIdx] = reward;
      } else {
        const nextStateTensor = tf.tensor2d([nextState]);
        const nextQ = await this.targetModel.predict(nextStateTensor).array();
        nextStateTensor.dispose();
        
        const maxNextQ = Math.max(...nextQ[0]);
        target[actionIdx] = reward + this.gamma * maxNextQ;
      }
      
      targets.push(target);
    }
    
    const xs = tf.tensor2d(states);
    const ys = tf.tensor2d(targets);
    
    const history = await this.model.fit(xs, ys, {
      epochs: 1,
      verbose: 0
    });
    
    const loss = history.history.loss[0];
    
    xs.dispose();
    ys.dispose();
    
    // Store recent loss for tracking
    this.stats.recentLosses.push(loss);
    if (this.stats.recentLosses.length > 100) {
      this.stats.recentLosses.shift();
    }
    
    // Update epsilon
    this.epsilon = Math.max(this.epsilonMin, this.epsilon * this.epsilonDecay);
    
    return loss;
  }

  async syncTargetModel() {
    const weights = this.model.getWeights();
    const weightsCopy = weights.map(w => w.clone());
    this.targetModel.setWeights(weightsCopy);
    weightsCopy.forEach(w => w.dispose());
  }

  updateLearningRate() {
    // Decay learning rate every 1000 games
    if (this.gamesPlayed > 0 && this.gamesPlayed % 1000 === 0) {
      const decayFactor = Math.pow(0.9, Math.floor(this.gamesPlayed / 1000));
      const newLR = Math.max(
        this.minLearningRate,
        this.initialLearningRate * decayFactor
      );
      
      if (newLR !== this.learningRate) {
        this.learningRate = newLR;
        this.model.optimizer.learningRate = newLR;
        console.log(`Learning rate adjusted to ${newLR.toFixed(6)}`);
      }
    }
  }

  async updateAfterGame(finalRewards) {
    this.gamesPlayed++;
    
    const totalReward = Object.values(finalRewards).reduce((sum, r) => sum + r, 0);
    this.stats.totalReward += totalReward;
    this.stats.gamesPlayed++;
    this.stats.avgReward = this.stats.totalReward / this.stats.gamesPlayed;
    
    if (this.experienceBuffer.length >= this.minBufferSize) {
      await this.train();
    }
    
    if (this.gamesPlayed % this.updateTargetEvery === 0) {
      await this.syncTargetModel();
    }
    
    // Update learning rate schedule
    this.updateLearningRate();
    
    if (this.gamesPlayed % 50 === 0) {
      setImmediate(() => {
        this.saveModels().catch(err => {
          console.error('Background save error:', err.message);
        });
      });
    }
  }

  async saveModels() {
    if (this._saving) return;
    
    this._saving = true;
    
    try {
      const modelsDir = path.dirname(this.modelPath);
      await saveModel(this.model, this.modelPath);
      await saveModel(this.soloModel, this.soloModelPath);
      
      const statsPath = path.join(modelsDir, 'stats.json');
      const statsToSave = {
        ...this.stats,
        epsilon: this.epsilon,
        learningRate: this.learningRate,
        gamesPlayed: this.gamesPlayed
      };
      fs.writeFileSync(statsPath, JSON.stringify(statsToSave, null, 2));
      
      const avgLoss = this.stats.recentLosses.length > 0
        ? this.stats.recentLosses.reduce((a, b) => a + b, 0) / this.stats.recentLosses.length
        : 0;
      
      console.log(`Models saved (Games: ${this.gamesPlayed}, Epsilon: ${this.epsilon.toFixed(4)}, LR: ${this.learningRate.toFixed(6)}, Loss: ${avgLoss.toFixed(4)})`);
    } catch (error) {
      console.error('Error saving models:', error.message);
    } finally {
      this._saving = false;
    }
  }

  async loadModels() {
    try {
      const mainModelExists = fs.existsSync(this.modelPath);
      const soloModelExists = fs.existsSync(this.soloModelPath);
      
      if (!mainModelExists || !soloModelExists) {
        return false;
      }
      
      this.model = await loadModel(this.modelPath);
      this.targetModel = await loadModel(this.modelPath);
      this.soloModel = await loadModel(this.soloModelPath);
      
      this.model.compile({
        optimizer: tf.train.adam(this.learningRate),
        loss: 'meanSquaredError',
        metrics: ['mae']
      });
      
      this.targetModel.compile({
        optimizer: tf.train.adam(this.learningRate),
        loss: 'meanSquaredError',
        metrics: ['mae']
      });
      
      this.soloModel.compile({
        optimizer: tf.train.adam(0.001),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
      });
      
      const statsPath = path.join(path.dirname(this.modelPath), 'stats.json');
      if (fs.existsSync(statsPath)) {
        const savedStats = JSON.parse(fs.readFileSync(statsPath, 'utf8'));
        
        if (savedStats.epsilon !== undefined) {
          this.epsilon = savedStats.epsilon;
        }
        
        if (savedStats.learningRate !== undefined) {
          this.learningRate = savedStats.learningRate;
          this.model.optimizer.learningRate = this.learningRate;
        }
        
        if (savedStats.gamesPlayed !== undefined) {
          this.gamesPlayed = savedStats.gamesPlayed;
        }
        
        this.stats = savedStats;
        this.stats.gamesPlayed = this.gamesPlayed;
        
        delete this.stats.epsilon;
        delete this.stats.learningRate;
      }
      
      console.log('Loaded existing enhanced models');
      console.log(`  Games played: ${this.gamesPlayed}`);
      console.log(`  Epsilon: ${this.epsilon.toFixed(4)}`);
      console.log(`  Learning rate: ${this.learningRate.toFixed(6)}`);
      
      return true;
    } catch (error) {
      console.error('Error loading models:', error);
      return false;
    }
  }

  getStats() {
    const avgLoss = this.stats.recentLosses.length > 0
      ? this.stats.recentLosses.reduce((a, b) => a + b, 0) / this.stats.recentLosses.length
      : 0;
    
    return {
      ...this.stats,
      epsilon: this.epsilon,
      learningRate: this.learningRate,
      experienceBufferSize: this.experienceBuffer.length,
      gamesPlayed: this.gamesPlayed,
      avgRecentLoss: avgLoss
    };
  }
}

module.exports = EnhancedBuckNeuralAI;
