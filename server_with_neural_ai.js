// SPDX-License-Identifier: GPL-3.0-only

const WebSocket = require('ws');
const fs = require('fs');
const path = require('path');
const http = require('http');
const { randomUUID } = require('crypto');
const express = require('express');
const BuckNeuralAI = require('./buck_neural_ai');
const NeuralAIIntegration = require('./neural_ai_integration');
const { TRUMP_CARDS, REGULAR_SUITS, CARD_VALUES, isTrumpCard, getCardSuit, getLeadingPlay } = require('./buck_card_rules');
const { getPartnerOdds, scoreOpeningPlay } = require('./buck_opening');

const PORT = process.env.PORT || 8080;
const publicServer = process.env.BUCK_PUBLIC === '1';
const HOST = publicServer ? '127.0.0.1' : '0.0.0.0';
const multiplayerCommands = [
  'MOVE', 'SOLO_DECISION', 'NEW_GAME', 'LEAVE_TABLE', 'SET_READY', 'SET_DISPLAY_NAME'
];
const publicCommands = new Set([...multiplayerCommands, 'SET_BEGINNER_MODE', 'SET_AI_DELAY']);

const app = express();
if (publicServer) {
  for (const [route, file] of [
    ['/', 'index.html'],
    ['/index.html', 'index.html'],
    ['/vue.global.prod.js', 'vue.global.prod.js'],
    ['/rules_of_buck.txt', 'rules_of_buck.txt'],
    ['/LICENSE', 'LICENSE']
  ]) {
    app.get(route, (req, res) => res.sendFile(path.join(__dirname, file)));
  }
} else {
  app.use(express.static(__dirname));
}

// HTTP server + WebSocket on same port
const server = http.createServer(app);
const wss = new WebSocket.Server(publicServer ? { server, maxPayload: 4096 } : { server });

server.listen(PORT, HOST, () => {
  console.log(`Buck HTTP + WebSocket game server with Neural AI listening on port ${PORT}`);
});

// Initialize Neural AI
let neuralAI = null;
let aiIntegration = null;
let useNeuralAI = true; // Toggle between neural and rule-based AI

// Initialize async
(async () => {
  neuralAI = new BuckNeuralAI();
  await neuralAI.initialize();
  aiIntegration = new NeuralAIIntegration(neuralAI);
  console.log('Neural AI system ready');
})();

// AI Learning System (legacy - will be replaced by neural network)
const LEARNING_FILE = path.join(__dirname, 'ai_learning_data.json');

let aiLearning = {
  gamesPlayed: 0,
  strategies: {
    trumpFlush: { attempts: 0, wins: 0, weight: 1.0 },
    aggressivePlay: { attempts: 0, wins: 0, weight: 1.0 },
    conservativePlay: { attempts: 0, wins: 0, weight: 1.0 },
    partnerSignaling: { attempts: 0, wins: 0, weight: 1.0 },
    soloPlayDecision: { attempts: 0, wins: 0, weight: 1.0 },
    soloAnnounceDecision: { attempts: 0, wins: 0, weight: 1.0 },
    highValueTrickWin: { attempts: 0, wins: 0, weight: 1.0 },
    lowValueTrickAvoid: { attempts: 0, wins: 0, weight: 1.0 },
    thresholdAggression: { attempts: 0, wins: 0, weight: 1.0 },
    trumpSaving: { attempts: 0, wins: 0, weight: 1.0 }
  },
  situationalStats: {
    leadingWithTrump: { attempts: 0, tricksWon: 0 },
    leadingWithAce: { attempts: 0, tricksWon: 0 },
    partnerWinning: { attempts: 0, tricksSaved: 0 },
    closeToThreshold: { attempts: 0, thresholdsReached: 0 }
  },
  playerStats: {
    1: { gamesPlayed: 0, stars: 0, roundsWon: 0 },
    2: { gamesPlayed: 0, stars: 0, roundsWon: 0 },
    3: { gamesPlayed: 0, stars: 0, roundsWon: 0 },
    4: { gamesPlayed: 0, stars: 0, roundsWon: 0 }
  }
};

function loadLearningData() {
  try {
    if (fs.existsSync(LEARNING_FILE)) {
      const data = fs.readFileSync(LEARNING_FILE, 'utf8');
      aiLearning = JSON.parse(data);
      // Legacy data loaded but not displayed (neural network uses models/stats.json)
    }
  } catch (error) {
    console.error('Error loading learning data:', error);
  }
}

function saveLearningData() {
  try {
    fs.writeFileSync(LEARNING_FILE, JSON.stringify(aiLearning, null, 2));
    console.log('AI learning data saved');
  } catch (error) {
    console.error('Error saving learning data:', error);
  }
}

function updateStrategyWeights() {
  for (const strategy in aiLearning.strategies) {
    const stats = aiLearning.strategies[strategy];
    if (stats.attempts > 10) {
      const successRate = stats.wins / stats.attempts;
      stats.weight = 0.5 + (successRate * 1.5);
    }
  }
}

function trackStrategy(strategyName, playerId) {
  if (!gameState.roundStrategies) {
    gameState.roundStrategies = {};
  }
  if (!gameState.roundStrategies[playerId]) {
    gameState.roundStrategies[playerId] = [];
  }
  gameState.roundStrategies[playerId].push(strategyName);
  aiLearning.strategies[strategyName].attempts++;
}

function recordStrategySuccess(playerId, won) {
  if (gameState.roundStrategies && gameState.roundStrategies[playerId]) {
    gameState.roundStrategies[playerId].forEach(strategy => {
      if (won) {
        aiLearning.strategies[strategy].wins++;
      }
    });
  }
}

loadLearningData();

const PLAYER_IDS = [1, 2, 3, 4];
const HUMAN_SEATS = {
  solo: [3],
  'human-2': [1, 3],
  'human-3': [1, 2, 3],
  human: PLAYER_IDS
};
const clients = new Map();
const seatTokens = new Map();
const readySeats = new Set();
const aiActions = new WeakMap();
let tableMode = null;
let idleTimer;

function waitingForPlayers() {
  return tableMode !== 'solo' && clients.size < (HUMAN_SEATS[tableMode]?.length ?? 0);
}

// Planets and named moons of planets and dwarf planets.
// https://ssd.jpl.nasa.gov/sats/discovery.html
const AI_NAMES = [
  'Mercury', 'Venus', 'Terra', 'Mars', 'Jupiter', 'Saturn', 'Uranus',
  'Neptune', 'Moon', 'Adrastea', 'Aegaeon', 'Aegir', 'Aitne', 'Albiorix',
  'Alvaldi', 'Amalthea', 'Ananke', 'Angrboda', 'Anthe', 'Aoede', 'Arche',
  'Ariel', 'Atlas', 'Autonoe', 'Bebhionn', 'Beli', 'Belinda', 'Bergelmir',
  'Bestla', 'Bianca', 'Caliban', 'Callirrhoe', 'Callisto', 'Calypso', 'Carme',
  'Carpo', 'Chaldene', 'Charon', 'Cordelia', 'Cressida', 'Cupid', 'Cyllene',
  'Daphnis', 'Deimos', 'Desdemona', 'Despina', 'Dia', 'Dione', 'Eggther',
  'Eirene', 'Elara', 'Enceladus', 'Epimetheus', 'Erinome', 'Erriapus', 'Ersa',
  'Euanthe', 'Eukelade', 'Eupheme', 'Euporie', 'Europa', 'Eurydome', 'Farbauti',
  'Fenrir', 'Ferdinand', 'Fornjot', 'Francisco', 'Galatea', 'Ganymede', 'Geirrod',
  'Gerd', 'Greip', 'Gridr', 'Gunnlod', 'Halimede', 'Harpalyke', 'Hati',
  'Hegemone', 'Helene', 'Helike', 'Hermippe', 'Herse', 'Himalia', 'Hippocamp',
  'Hydra', 'Hyperion', 'Hyrrokkin', 'Iapetus', 'Ijiraq', 'Io', 'Iocaste',
  'Isonoe', 'Janus', 'Jarnsaxa', 'Juliet', 'Kale', 'Kallichore', 'Kalyke',
  'Kari', 'Kerberos', 'Kiviuq', 'Kore', 'Laomedeia', 'Larissa', 'Leda',
  'Loge', 'Lysithea', 'Mab', 'Margaret', 'Megaclite', 'Methone', 'Metis',
  'Mimas', 'Miranda', 'Mneme', 'Mundilfari', 'Naiad', 'Narvi', 'Nereid',
  'Neso', 'Nix', 'Oberon', 'Ophelia', 'Orthosie', 'Paaliaq', 'Pallene',
  'Pan', 'Pandia', 'Pandora', 'Pasiphae', 'Pasithee', 'Perdita', 'Philophrosyne',
  'Phobos', 'Phoebe', 'Polydeuces', 'Portia', 'Praxidike', 'Prometheus', 'Prospero',
  'Proteus', 'Psamathe', 'Puck', 'Rhea', 'Rosalind', 'Sao', 'Setebos',
  'Siarnaq', 'Sinope', 'Skathi', 'Skoll', 'Skrymir', 'Sponde', 'Stephano',
  'Styx', 'Surtur', 'Suttungr', 'Sycorax', 'Tarqeq', 'Tarvos', 'Taygete',
  'Telesto', 'Tethys', 'Thalassa', 'Thebe', 'Thelxinoe', 'Themisto', 'Thiazzi',
  'Thrymr', 'Thyone', 'Titan', 'Titania', 'Trinculo', 'Triton', 'Umbriel',
  'Valetudo', 'Ymir', 'Dysnomia', 'Hiʻiaka', 'Namaka'
].filter(name => name.length <= 5);

function createGameState(mode) {
  const humanSeats = mode === 'training' ? [] : HUMAN_SEATS[mode] ?? HUMAN_SEATS.solo;
  const players = Object.fromEntries(PLAYER_IDS.map(id => [id, {
    id, hand: [], stars: 0, isAI: !humanSeats.includes(id)
  }]));

  if (mode && mode !== 'training' && humanSeats.length < PLAYER_IDS.length) {
    const available = [...AI_NAMES];
    for (const player of Object.values(players)) {
      if (player.isAI) {
        const index = Math.floor(Math.random() * available.length);
        player.displayName = available.splice(index, 1)[0];
      }
    }
  }

  return {
    players,
    currentDealer: 1,
    currentTrick: [],
    currentLeader: null,
    currentTurn: null,
    tricksWon: { 1: [], 2: [], 3: [], 4: [] },
    roundNumber: 0,
    trickHistory: [],
    roundPoints: { 1: 0, 2: 0, 3: 0, 4: 0 },
    partnerships: null,
    soloPlayer: null,
    soloAnnounced: false,
    soloPartnerFound: false,
    endgameActive: false,
    endgamePartnerships: null,
    waitingForSoloDecision: false,
    soloDecisionPlayer: null,
    playedCards: [],
    playerVoids: { 1: [], 2: [], 3: [], 4: [] },
    playerShownSuits: { 1: [], 2: [], 3: [], 4: [] },
    aiDelay: 1000,
    beginnerMode: false,
    gamePaused: false,
    stepMode: false,
    blackQueensPlayed: { QC: null, QS: null },
    playerPositionMap: { 1: 1, 2: 2, 3: 3, 4: 4 },
    positionToPlayerMap: { 1: 1, 2: 2, 3: 3, 4: 4 },
    trainingMode: false,
    roundStrategies: {},
    trainingGamesTarget: 0,
    trainingGamesCompleted: 0,
    gameOver: false
  };
}

let gameState = createGameState();

function scheduleGameAction(action, delay) {
  const scheduledGame = gameState;
  return setTimeout(() => {
    if (scheduledGame === gameState) action();
  }, delay);
}

function createDeck() {
  const deck = [...TRUMP_CARDS];
  Object.values(REGULAR_SUITS).forEach(suit => {
    deck.push(...suit);
  });
  return deck;
}

function shuffleDeck(deck) {
  const shuffled = [...deck];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled;
}

function dealCards() {
  const deck = shuffleDeck(createDeck());
  const hands = { 1: [], 2: [], 3: [], 4: [] };
  
  let cardIndex = 0;
  const dealerOrder = [
    (gameState.currentDealer % 4) + 1,
    ((gameState.currentDealer + 1) % 4) + 1,
    ((gameState.currentDealer + 2) % 4) + 1,
    ((gameState.currentDealer + 3) % 4) + 1
  ];
  
  for (let player of dealerOrder) {
    hands[player].push(...deck.slice(cardIndex, cardIndex + 3));
    cardIndex += 3;
  }
  
  for (let player of dealerOrder) {
    hands[player].push(...deck.slice(cardIndex, cardIndex + 2));
    cardIndex += 2;
  }
  
  for (let player of dealerOrder) {
    hands[player].push(...deck.slice(cardIndex, cardIndex + 3));
    cardIndex += 3;
  }
  
  return hands;
}

function getNextPlayerInOrder(currentPlayerId) {
  const currentPosition = gameState.playerPositionMap[currentPlayerId];
  const nextPosition = (currentPosition % 4) + 1;
  const nextPlayerId = gameState.positionToPlayerMap[nextPosition];
  return nextPlayerId;
}

function determineLead() {
  if (gameState.currentTrick.length === 0) {
    return getNextPlayerInOrder(gameState.currentDealer);
  }
  return gameState.currentLeader;
}

function getRemainingSuitCounts() {
  const suits = { ...REGULAR_SUITS, TRUMP: TRUMP_CARDS };
  return Object.fromEntries(Object.entries(suits).map(([suit, cards]) => [
    suit,
    cards.filter(card => !gameState.playedCards.includes(card)).length
  ]));
}

function isValidPlay(card, hand, ledCard) {
  if (!ledCard) return true;
  
  const ledSuit = getCardSuit(ledCard);
  const cardSuit = getCardSuit(card);
  
  if (ledSuit === cardSuit) return true;
  
  const hasSuit = hand.some(c => getCardSuit(c) === ledSuit);
  return !hasSuit;
}

function getTrickWinner(trick) {
  return trick.length === 4 ? getLeadingPlay(trick).playerId : null;
}

function calculatePoints(tricks) {
  let points = 0;
  tricks.forEach(trick => {
    trick.forEach(play => {
      const rank = play.card[0];
      points += CARD_VALUES[rank] || 0;
    });
  });
  return points;
}

function determinePartnerships() {
  let qcPlayer = null;
  let qsPlayer = null;
  
  for (let pid in gameState.players) {
    const hand = gameState.players[pid].hand;
    if (hand.includes('QC')) qcPlayer = parseInt(pid);
    if (hand.includes('QS')) qsPlayer = parseInt(pid);
  }
  
  if (qcPlayer === qsPlayer) {
    gameState.soloPlayer = qcPlayer;
    gameState.soloAnnounced = false;
    gameState.soloPartnerFound = false;
    return null;
  }
  
  return {
    blackQueens: [qcPlayer, qsPlayer],
    opposition: [1, 2, 3, 4].filter(p => p !== qcPlayer && p !== qsPlayer)
  };
}

function arrangeEndgamePositions() {
  const humanPlayerId = 3;
  
  const team1 = gameState.endgamePartnerships.team1;
  const team2 = gameState.endgamePartnerships.team2;
  
  let humanPartner = null;
  let opponents = [];
  
  if (team1.includes(humanPlayerId)) {
    humanPartner = team1.find(p => p !== humanPlayerId);
    opponents = team2;
  } else {
    humanPartner = team2.find(p => p !== humanPlayerId);
    opponents = team1;
  }
  
  gameState.playerPositionMap = { 1: 1, 2: 2, 3: 3, 4: 4 };
  gameState.positionToPlayerMap = { 1: 1, 2: 2, 3: 3, 4: 4 };
  
  gameState.playerPositionMap[humanPlayerId] = 3;
  gameState.positionToPlayerMap[3] = humanPlayerId;
  
  gameState.playerPositionMap[humanPartner] = 1;
  gameState.positionToPlayerMap[1] = humanPartner;
  
  gameState.playerPositionMap[opponents[0]] = 2;
  gameState.positionToPlayerMap[2] = opponents[0];
  
  gameState.playerPositionMap[opponents[1]] = 4;
  gameState.positionToPlayerMap[4] = opponents[1];
}

function awardStars() {
  const result = { round: gameState.roundNumber, winners: [], stars: 0 };
  function award(winners, stars, message) {
    for (const id of winners) {
      const player = gameState.players[id];
      player.stars = Math.min(10, player.stars + stars);
    }
    result.winners = winners;
    result.stars = stars;
    broadcast('INFO', message);
  }

  if (gameState.endgameActive) {
    const [team1Player1, team1Player2] = gameState.endgamePartnerships.team1;
    const [team2Player1, team2Player2] = gameState.endgamePartnerships.team2;
    
    const team1Tricks = [...gameState.tricksWon[team1Player1], ...gameState.tricksWon[team1Player2]];
    const team2Tricks = [...gameState.tricksWon[team2Player1], ...gameState.tricksWon[team2Player2]];
    
    const team1Points = calculatePoints(team1Tricks);
    const team2Points = calculatePoints(team2Tricks);
    result.teams = [
      { players: gameState.endgamePartnerships.team1, points: team1Points },
      { players: gameState.endgamePartnerships.team2, points: team2Points }
    ];
    
    let team1Won = false;
    let team2Won = false;
    
    if (team1Points === 60 && team2Points === 60) {
      broadcast('INFO', 'Tie! No stars awarded this round.');
    } else if (team1Points > 90) {
      award([team1Player1, team1Player2], 2, `Team 1 (Players ${team1Player1} & ${team1Player2}) earned 2 stars! (${team1Points} points)`);
      team1Won = true;
    } else if (team1Points > 60) {
      award([team1Player1, team1Player2], 1, `Team 1 (Players ${team1Player1} & ${team1Player2}) earned 1 star! (${team1Points} points)`);
      team1Won = true;
    } else if (team2Points > 90) {
      award([team2Player1, team2Player2], 2, `Team 2 (Players ${team2Player1} & ${team2Player2}) earned 2 stars! (${team2Points} points)`);
      team2Won = true;
    } else if (team2Points > 60) {
      award([team2Player1, team2Player2], 1, `Team 2 (Players ${team2Player1} & ${team2Player2}) earned 1 star! (${team2Points} points)`);
      team2Won = true;
    }
    
    if (team1Won) {
      recordStrategySuccess(team1Player1, true);
      recordStrategySuccess(team1Player2, true);
      recordStrategySuccess(team2Player1, false);
      recordStrategySuccess(team2Player2, false);
    } else if (team2Won) {
      recordStrategySuccess(team1Player1, false);
      recordStrategySuccess(team1Player2, false);
      recordStrategySuccess(team2Player1, true);
      recordStrategySuccess(team2Player2, true);
    }
  } else if (gameState.soloPlayer !== null) {
    const soloTricks = gameState.tricksWon[gameState.soloPlayer];
    const soloPoints = calculatePoints(soloTricks);
    const soloTeam = [gameState.soloPlayer];
    const hasPartner = gameState.soloAnnounced && gameState.soloPartnerFound;
    const partnerPoints = hasPartner ? calculatePoints(gameState.tricksWon[gameState.soloPartner]) : 0;
    if (hasPartner) soloTeam.push(gameState.soloPartner);
    const partnershipPoints = soloPoints + partnerPoints;
    const opposition = PLAYER_IDS.filter(id => !soloTeam.includes(id));
    const oppPoints = 120 - partnershipPoints;
    result.teams = [
      { players: soloTeam, points: partnershipPoints, blackQueens: true },
      { players: opposition, points: oppPoints }
    ];
    
    let soloWon = false;
    
    if (gameState.soloAnnounced && !gameState.soloPartnerFound) {
      if (soloPoints > 90) {
        award([gameState.soloPlayer], 2, `Player ${gameState.soloPlayer} earned 2 stars!`);
        soloWon = true;
      } else if (soloPoints > 60) {
        award([gameState.soloPlayer], 1, `Player ${gameState.soloPlayer} earned 1 star!`);
        soloWon = true;
      }
      
      if (oppPoints >= 60) {
        award(opposition, 2, `Opposition earned 2 stars each!`);
      }
      
      recordStrategySuccess(gameState.soloPlayer, soloWon);
      [1, 2, 3, 4].filter(p => p !== gameState.soloPlayer).forEach(p => {
        recordStrategySuccess(p, !soloWon);
      });
    } else if (hasPartner) {
      if (partnershipPoints > 90) {
        award([gameState.soloPlayer, gameState.soloPartner], 2, `Partnership earned 2 stars each!`);
        soloWon = true;
      } else if (partnershipPoints > 60) {
        award([gameState.soloPlayer, gameState.soloPartner], 1, `Partnership earned 1 star each!`);
        soloWon = true;
      } else {
        award(opposition, 2, `Opposition earned 2 stars each!`);
      }
      
      recordStrategySuccess(gameState.soloPlayer, soloWon);
      recordStrategySuccess(gameState.soloPartner, soloWon);
      [1, 2, 3, 4].filter(p => p !== gameState.soloPlayer && p !== gameState.soloPartner).forEach(p => {
        recordStrategySuccess(p, !soloWon);
      });
    } else {
      if (soloPoints === 120) {
        award([gameState.soloPlayer], 4, `Player ${gameState.soloPlayer} earned 4 stars!`);
        soloWon = true;
      } else if (soloPoints > 90) {
        award([gameState.soloPlayer], 3, `Player ${gameState.soloPlayer} earned 3 stars!`);
        soloWon = true;
      } else if (soloPoints > 60) {
        award([gameState.soloPlayer], 2, `Player ${gameState.soloPlayer} earned 2 stars!`);
        soloWon = true;
      } else {
        award(opposition, 3, 'Opposition earned 3 stars each!');
      }
      
      recordStrategySuccess(gameState.soloPlayer, soloWon);
      [1, 2, 3, 4].filter(p => p !== gameState.soloPlayer).forEach(p => {
        recordStrategySuccess(p, !soloWon);
      });
    }
  } else {
    const bqTricks = [...gameState.tricksWon[gameState.partnerships.blackQueens[0]], 
                      ...gameState.tricksWon[gameState.partnerships.blackQueens[1]]];
    const oppTricks = [...gameState.tricksWon[gameState.partnerships.opposition[0]], 
                       ...gameState.tricksWon[gameState.partnerships.opposition[1]]];
    
    const bqPoints = calculatePoints(bqTricks);
    const oppPoints = calculatePoints(oppTricks);
    result.teams = [
      { players: gameState.partnerships.blackQueens, points: bqPoints, blackQueens: true },
      { players: gameState.partnerships.opposition, points: oppPoints }
    ];
    
    let bqWon = false;
    
    if (bqPoints > 90) {
      award(gameState.partnerships.blackQueens, 2, `Black Queens earned 2 stars each!`);
      bqWon = true;
    } else if (bqPoints > 60) {
      award(gameState.partnerships.blackQueens, 1, `Black Queens earned 1 star each!`);
      bqWon = true;
    } else if (oppPoints >= 60) {
      award(gameState.partnerships.opposition, 2, `Opposition earned 2 stars each!`);
    }
    
    gameState.partnerships.blackQueens.forEach(p => {
      recordStrategySuccess(p, bqWon);
    });
    gameState.partnerships.opposition.forEach(p => {
      recordStrategySuccess(p, !bqWon);
    });
  }
  
  for (let pid = 1; pid <= 4; pid++) {
    broadcast('INFO', `Player ${pid}: ${gameState.players[pid].stars}/10 stars`);
  }
  
  broadcast('ROUND_RESULT', JSON.stringify(result));
  gameState.roundStrategies = {};
  
  // Neural AI: Process round end
  if (tableMode !== 'human' && aiIntegration && useNeuralAI) {
    aiIntegration.onRoundEnd(gameState).catch(err => {
      console.error('Error in neural AI round end:', err);
    });
  }
}

function checkEndgame() {
  const playersAt10 = Object.values(gameState.players).filter(p => p.stars >= 10);
  
  if (playersAt10.length === 2 && !gameState.endgameActive) {
    gameState.endgameActive = true;
    
    const tenStarPlayers = playersAt10.map(p => p.id);
    const lessThan10Players = [1, 2, 3, 4].filter(p => !tenStarPlayers.includes(p));
    
    gameState.endgamePartnerships = {
      team1: [tenStarPlayers[0], lessThan10Players[0]],
      team2: [tenStarPlayers[1], lessThan10Players[1]]
    };
    
    arrangeEndgamePositions();
    broadcast('ENDGAME_SEATING', JSON.stringify({
      teams: gameState.endgamePartnerships, positions: gameState.playerPositionMap
    }));
    
    broadcast('INFO', 'ðŸŽ¯ ENDGAME ACTIVATED! ðŸŽ¯');
    broadcast('INFO', `Team 1: Player ${gameState.endgamePartnerships.team1[0]} (10â˜…) & Player ${gameState.endgamePartnerships.team1[1]} (${gameState.players[gameState.endgamePartnerships.team1[1]].stars}â˜…)`);
    broadcast('INFO', `Team 2: Player ${gameState.endgamePartnerships.team2[0]} (10â˜…) & Player ${gameState.endgamePartnerships.team2[1]} (${gameState.players[gameState.endgamePartnerships.team2[1]].stars}â˜…)`);
    broadcast('INFO', 'Partnerships are now FIXED until game end!');
    
    return false;
  }
  
  const playersAt10Count = Object.values(gameState.players).filter(p => p.stars >= 10).length;
  return playersAt10Count >= 3;
}

function broadcast(topic, content) {
  const message = {
    type: 'BROADCAST',
    topic: topic,
    content: String(content)
  };
  
  if (!gameState.trainingMode) {
    clients.forEach((ws, playerId) => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(message));
      }
    });
  }
}

function sendToPlayer(playerId, message) {
  if (gameState.trainingMode) return;
  
  const ws = clients.get(playerId);
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(message));
  }
}

function startNewRound() {
  gameState.roundNumber++;
  gameState.currentTurn = null;
  gameState.currentTrick = [];
  gameState.tricksWon = { 1: [], 2: [], 3: [], 4: [] };
  gameState.trickHistory = [];
  gameState.roundPoints = { 1: 0, 2: 0, 3: 0, 4: 0 };
  gameState.soloPlayer = null;
  gameState.soloAnnounced = false;
  gameState.soloPartnerFound = false;
  gameState.soloPartner = null;
  gameState.waitingForSoloDecision = false;
  gameState.soloDecisionPlayer = null;
  gameState.playedCards = [];
  gameState.playerVoids = { 1: [], 2: [], 3: [], 4: [] };
  gameState.playerShownSuits = { 1: [], 2: [], 3: [], 4: [] };
  gameState.blackQueensPlayed = { QC: null, QS: null };
  gameState.roundStrategies = {};
  
  broadcast('INFO', `\n========== ROUND ${gameState.roundNumber} ==========`);
  broadcast('INFO', `Dealer: Player ${gameState.currentDealer}`);
  
  const hands = dealCards();
  const remainingSuitCounts = getRemainingSuitCounts();
  
  for (let pid = 1; pid <= 4; pid++) {
    gameState.players[pid].hand = hands[pid];
    sendToPlayer(pid, {
      type: 'DEAL',
      hand: hands[pid],
      remainingSuitCounts
    });
  }
  
  gameState.partnerships = determinePartnerships();
  
  // Neural AI: Notify round start
  if (tableMode !== 'human' && aiIntegration && useNeuralAI) {
    aiIntegration.onRoundStart(gameState);
  }
  
  if (gameState.soloPlayer !== null && !gameState.endgameActive) {
    gameState.waitingForSoloDecision = true;
    gameState.soloDecisionPlayer = gameState.soloPlayer;
    
    broadcast('INFO', `Player ${gameState.soloPlayer} has both black Queens!`);
    broadcast('DECIDE_SOLO', String(gameState.soloPlayer));
    
    queueAIAction();
  } else {
    if (gameState.partnerships) {
      broadcast('INFO', `Partnerships: Black Queens vs Opposition`);
    } else if (gameState.endgameActive) {
      broadcast('INFO', 'Endgame continues');
    }
    
    gameState.currentLeader = determineLead();
    gameState.currentTurn = gameState.currentLeader;
    announceTurn();
  }
}

function handleSoloDecision(playerId, decision) {
  if (!gameState.waitingForSoloDecision || gameState.soloDecisionPlayer !== playerId) {
    return;
  }
  
  gameState.waitingForSoloDecision = false;
  
  if (decision === 'PLAY_SOLO') {
    gameState.soloAnnounced = false;
    broadcast('INFO', `Player ${playerId} chose to PLAY SOLO!`);
  } else {
    gameState.soloAnnounced = true;
    broadcast('INFO', `Player ${playerId} ANNOUNCED SOLO`);
  }
  
  gameState.currentLeader = determineLead();
  gameState.currentTurn = gameState.currentLeader;
  announceTurn();
}

function getTrickPoints(trick) {
  let points = 0;
  trick.forEach(play => {
    const rank = play.card[0];
    points += CARD_VALUES[rank] || 0;
  });
  return points;
}

function playCard(playerId, card) {
  if (gameState.gameOver || gameState.waitingForSoloDecision || gameState.currentTurn !== playerId) {
    return { valid: false, message: 'INVALID: Not your turn' };
  }

  if (gameState.currentTrick.length === 4) {
    return { valid: false, message: 'INVALID: Wait for the next trick' };
  }
  
  const player = gameState.players[playerId];
  
  if (!player.hand.includes(card)) {
    return { valid: false, message: 'INVALID: Card not in hand' };
  }
  
  const ledCard = gameState.currentTrick.length > 0 ? gameState.currentTrick[0].card : null;
  
  if (!isValidPlay(card, player.hand, ledCard)) {
    return { valid: false, message: 'INVALID: Must follow suit' };
  }
  
  player.hand = player.hand.filter(c => c !== card);
  gameState.currentTrick.push({ playerId, card });
  gameState.playedCards.push(card);
  
  if (!gameState.endgameActive) {
    if (card === 'QC') {
      gameState.blackQueensPlayed.QC = playerId;
      broadcast('BLACK_QUEEN_PLAYED', JSON.stringify({ queen: 'QC', playerId }));
    } else if (card === 'QS') {
      gameState.blackQueensPlayed.QS = playerId;
      broadcast('BLACK_QUEEN_PLAYED', JSON.stringify({ queen: 'QS', playerId }));
    }
  }
  
  const cardSuit = getCardSuit(card);
  if (!gameState.playerShownSuits[playerId].includes(cardSuit)) {
    gameState.playerShownSuits[playerId].push(cardSuit);
  }
  
  if (ledCard) {
    const ledSuit = getCardSuit(ledCard);
    const cardPlayedSuit = getCardSuit(card);
    if (ledSuit !== cardPlayedSuit && !gameState.playerVoids[playerId].includes(ledSuit)) {
      gameState.playerVoids[playerId].push(ledSuit);
    }
  }
  
  broadcast('UPDATE', `Player ${playerId} played ${card}`);
  
  if (gameState.currentTrick.length === 4) {
    const winner = getTrickWinner(gameState.currentTrick);
    const trickPoints = getTrickPoints(gameState.currentTrick);
    gameState.tricksWon[winner].push([...gameState.currentTrick]);
    
    gameState.roundPoints[winner] += trickPoints;
    
    gameState.trickHistory.push({
      trickNumber: gameState.trickHistory.length + 1,
      cards: [...gameState.currentTrick],
      winner: winner,
      points: trickPoints
    });
    
    console.log(`\n=== TRICK ${gameState.trickHistory.length} COMPLETE ===`);
    console.log(`Winner: Player ${winner} | Points: ${trickPoints}`);
    console.log(`Round Points - P1: ${gameState.roundPoints[1]}, P2: ${gameState.roundPoints[2]}, P3: ${gameState.roundPoints[3]}, P4: ${gameState.roundPoints[4]}`);
    
    broadcast('TRICK_COMPLETE', JSON.stringify({
      winner: winner,
      points: trickPoints,
      cards: gameState.currentTrick,
      trickNumber: gameState.trickHistory.length,
      roundPoints: gameState.roundPoints
    }));
    
    // Neural AI: Process trick completion
    if (tableMode !== 'human' && aiIntegration && useNeuralAI) {
      aiIntegration.onTrickComplete(gameState, winner, trickPoints);
    }
    
    if (gameState.soloPlayer !== null && gameState.soloAnnounced && !gameState.soloPartnerFound) {
      if (winner !== gameState.soloPlayer) {
        gameState.soloPartnerFound = true;
        gameState.soloPartner = winner;
        broadcast('INFO', `Player ${winner} partnered with Player ${gameState.soloPlayer}!`);
      }
    }
    
    broadcast('UPDATE', `Player ${winner} wins the trick!`);
    
    const betweenRoundsDelay = gameState.trainingMode ? 0 : 2000;
    const trickDelay = !gameState.trainingMode && gameState.beginnerMode
      ? Math.max(500, Math.min(3000, gameState.aiDelay * 2))
      : betweenRoundsDelay;
    scheduleGameAction(() => {
      gameState.currentTrick = [];
      broadcast('TRICK_CLEARED', '');
      
      if (player.hand.length === 0) {
        gameState.currentTurn = null;
        awardStars();
        
        if (checkEndgame()) {
          gameState.gameOver = true;
          broadcast('INFO', 'ðŸŽ‰ GAME OVER! ðŸŽ‰');
          if (!gameState.trainingMode) broadcastTableStatus();
          
          // Neural AI: Process game end
          if (tableMode !== 'human' && aiIntegration && useNeuralAI) {
            aiIntegration.onGameEnd(gameState).catch(err => {
              console.error('Error in neural AI game end:', err);
            });
          }
          
          if (tableMode === 'human') return;

          aiLearning.gamesPlayed++;
          for (let pid = 1; pid <= 4; pid++) {
            aiLearning.playerStats[pid].gamesPlayed++;
            aiLearning.playerStats[pid].stars += gameState.players[pid].stars;
          }
          
          updateStrategyWeights();
          saveLearningData();
          
          if (gameState.trainingMode) {
            gameState.trainingGamesCompleted++;
            
            if (gameState.trainingGamesCompleted % 10 === 0 || gameState.trainingGamesCompleted >= gameState.trainingGamesTarget) {
              clients.forEach((ws) => {
                if (ws.readyState === WebSocket.OPEN) {
                  ws.send(JSON.stringify({
                    type: 'TRAINING_PROGRESS',
                    completed: gameState.trainingGamesCompleted,
                    total: gameState.trainingGamesTarget
                  }));
                }
              });
            }
            
            if (gameState.trainingGamesCompleted >= gameState.trainingGamesTarget) {
              gameState.trainingMode = false;
              console.log(`\nTraining complete! ${gameState.trainingGamesCompleted} games played`);
              
              clients.forEach((ws) => {
                if (ws.readyState === WebSocket.OPEN) {
                  ws.send(JSON.stringify({
                    type: 'TRAINING_STOPPED',
                    stats: aiIntegration ? aiIntegration.getStats() : {
                      gamesPlayed: aiLearning.gamesPlayed,
                      strategies: aiLearning.strategies,
                      playerStats: aiLearning.playerStats
                    }
                  }));
                }
              });
            } else {
              console.log(`Training progress: ${gameState.trainingGamesCompleted}/${gameState.trainingGamesTarget}`);
              startTrainingGame();
            }
          }
          return;
        }
        
        gameState.currentDealer = getNextPlayerInOrder(gameState.currentDealer);
        scheduleGameAction(() => startNewRound(), betweenRoundsDelay);
      } else {
        gameState.currentLeader = winner;
        gameState.currentTurn = winner;
        announceTurn();
      }
    }, trickDelay);
  } else {
    gameState.currentTurn = getNextPlayerInOrder(gameState.currentTurn);
    announceTurn();
  }
  
  return { valid: true, message: 'OK' };
}

// Rule-based AI functions (fallback)
function getCardValue(card) {
  const rank = card[0];
  return CARD_VALUES[rank] || 0;
}

function sortCardsByValue(cards) {
  return [...cards].sort((a, b) => getCardValue(b) - getCardValue(a));
}

function sortCardsByStrength(cards, ledSuit) {
  return [...cards].sort((a, b) => {
    const aIsTrump = isTrumpCard(a);
    const bIsTrump = isTrumpCard(b);
    
    if (aIsTrump && !bIsTrump) return -1;
    if (!aIsTrump && bIsTrump) return 1;
    
    if (aIsTrump && bIsTrump) {
      return TRUMP_CARDS.indexOf(a) - TRUMP_CARDS.indexOf(b);
    }
    
    const aSuit = getCardSuit(a);
    const bSuit = getCardSuit(b);
    
    if (ledSuit) {
      if (aSuit === ledSuit && bSuit !== ledSuit) return -1;
      if (aSuit !== ledSuit && bSuit === ledSuit) return 1;
    }
    
    if (aSuit === bSuit) {
      const suitCards = aSuit === 'C' ? REGULAR_SUITS.C :
                        aSuit === 'S' ? REGULAR_SUITS.S :
                        aSuit === 'H' ? REGULAR_SUITS.H : [];
      return suitCards.indexOf(a) - suitCards.indexOf(b);
    }
    
    return 0;
  });
}

function findCardThatTakesLead(playerId, validCards) {
  return validCards.find(card =>
    getLeadingPlay([...gameState.currentTrick, { playerId, card }]).playerId === playerId);
}

function getPointsThresholdStrategy(playerId, partnerOdds) {
  const points = gameState.roundPoints[playerId];
  const partnerPoints = Object.entries(partnerOdds).reduce((total, [id, probability]) =>
    total + probability * gameState.roundPoints[id], 0);
  const myPoints = points + partnerPoints;
  const possiblePartners = Object.keys(partnerOdds);
  const guaranteedPoints = possiblePartners.length
    ? points + Math.min(...possiblePartners.map(id => gameState.roundPoints[id]))
    : points;
  
  const strategy = {
    myPoints,
    needPoints: 0,
    shouldAvoidWinning: false,
    playAggressive: false
  };
  
  const aggressiveWeight = aiLearning.strategies.aggressivePlay.weight;
  const conservativeWeight = aiLearning.strategies.conservativePlay.weight;
  
  if (gameState.endgameActive) {
    if (guaranteedPoints > 90) {
      strategy.shouldAvoidWinning = true;
      trackStrategy('conservativePlay', playerId);
    } else if (myPoints >= 55 && myPoints <= 60) {
      strategy.needPoints = 61 - myPoints;
      strategy.playAggressive = aggressiveWeight > 1.0;
      trackStrategy('aggressivePlay', playerId);
    } else {
      strategy.needPoints = 61 - myPoints;
      strategy.playAggressive = aggressiveWeight > conservativeWeight;
    }
  } else {
    const isBlackQueens = gameState.soloPlayer === null && ['QC', 'QS'].some(queen =>
      gameState.players[playerId].hand.includes(queen) || gameState.blackQueensPlayed[queen] === playerId);
    
    if (isBlackQueens) {
      if (guaranteedPoints > 90) {
        strategy.shouldAvoidWinning = true;
        trackStrategy('conservativePlay', playerId);
      } else if (myPoints >= 55) {
        strategy.needPoints = 91 - myPoints;
        strategy.playAggressive = aggressiveWeight > 1.0;
        trackStrategy('aggressivePlay', playerId);
      }
    } else {
      if (guaranteedPoints >= 60) {
        strategy.shouldAvoidWinning = true;
        trackStrategy('conservativePlay', playerId);
      } else {
        strategy.needPoints = Math.max(0, 60 - myPoints);
        strategy.playAggressive = aggressiveWeight > 1.0;
        trackStrategy('aggressivePlay', playerId);
      }
    }
  }
  
  return strategy;
}

function analyzeHandStrength(hand) {
  let trumpCount = 0;
  let highTrumps = 0;
  let aces = 0;
  let totalPoints = 0;
  
  hand.forEach(card => {
    const rank = card[0];
    totalPoints += CARD_VALUES[rank] || 0;
    
    if (isTrumpCard(card)) {
      trumpCount++;
      if (rank === 'Q' || rank === 'J') highTrumps++;
    }
    if (rank === 'A') aces++;
  });
  
  let strength = trumpCount * 5 + highTrumps * 10 + aces * 8 + totalPoints / 2;
  
  return {
    trumpCount,
    highTrumps,
    aces,
    strength,
    veryStrong: strength >= 85,
    strong: strength >= 65
  };
}

function decideSoloPlay(playerId) {
  const hand = gameState.players[playerId].hand;
  const analysis = analyzeHandStrength(hand);
  
  const soloWeight = aiLearning.strategies.soloPlayDecision.weight;
  const announceWeight = aiLearning.strategies.soloAnnounceDecision.weight;
  
  console.log(`\nPlayer ${playerId} deciding solo play:`);
  console.log(`  Hand strength: ${analysis.strength.toFixed(1)} (trumps: ${analysis.trumpCount}, high: ${analysis.highTrumps}, aces: ${analysis.aces})`);
  console.log(`  Weights - Solo: ${soloWeight.toFixed(2)}, Announce: ${announceWeight.toFixed(2)}`);
  
  if (analysis.veryStrong || (analysis.strength >= 70 && analysis.trumpCount >= 10)) {
    console.log(`  Decision: PLAY SOLO (very strong hand)`);
    trackStrategy('soloPlayDecision', playerId);
    return 'PLAY_SOLO';
  }
  
  if (analysis.strong && analysis.trumpCount >= 8 && soloWeight > announceWeight) {
    console.log(`  Decision: PLAY SOLO (strong hand + favorable weights)`);
    trackStrategy('soloPlayDecision', playerId);
    return 'PLAY_SOLO';
  }
  
  console.log(`  Decision: ANNOUNCE SOLO (needs partner)`);
  trackStrategy('soloAnnounceDecision', playerId);
  return 'ANNOUNCE_SOLO';
}

function announceTurn() {
  broadcast('TURN', String(gameState.currentTurn));
  if (gameState.stepMode && gameState.players[gameState.currentTurn]?.isAI) {
    broadcast('INFO', `Step Mode: Player ${gameState.currentTurn}'s turn`);
  }
  queueAIAction();
}

function queueAIAction(step = false) {
  const state = gameState;
  const solo = state.waitingForSoloDecision;
  const playerId = solo ? state.soloDecisionPlayer : state.currentTurn;
  const canRun = () => state === gameState && !waitingForPlayers()
    && !state.gameOver && (solo
      ? state.waitingForSoloDecision && state.soloDecisionPlayer === playerId
      : (!state.stepMode || step) && !state.gamePaused && state.currentTurn === playerId
        && state.currentTrick.length < 4 && state.players[playerId].hand.length > 0);

  if (!state.players[playerId]?.isAI || !canRun()) return;
  const pending = aiActions.get(state);
  if (pending) {
    if (!step || !pending.timer) return;
    clearTimeout(pending.timer);
  }
  const request = { timer: null };
  aiActions.set(state, request);
  request.timer = scheduleGameAction(async () => {
    request.timer = null;
    let action;
    try {
      if (canRun()) action = solo ? await selectAISolo(playerId) : await selectAICard(playerId);
    } catch (error) {
      console.error('Error selecting an AI action:', error);
    } finally {
      aiActions.delete(state);
    }
    if (!action || !canRun()) return;
    if (solo) handleSoloDecision(playerId, action);
    else playCard(playerId, action);
  }, state.trainingMode || step ? 0 : state.aiDelay);
}

async function selectAISolo(playerId) {
  const state = gameState;
  if (useNeuralAI && aiIntegration) {
    try {
      return await aiIntegration.decideSolo(state, playerId);
    } catch (error) {
      console.error('Error in neural solo decision:', error);
    }
  }
  if (state === gameState) return decideSoloPlay(playerId);
}

async function selectAICard(playerId) {
  const activeGame = gameState;
  const player = activeGame.players[playerId];
  const hand = player.hand;
  
  
  const ledCard = gameState.currentTrick.length > 0 ? gameState.currentTrick[0].card : null;
  const ledSuit = ledCard ? getCardSuit(ledCard) : null;
  
  let validCards;
  if (!ledCard) {
    validCards = hand;
  } else {
    const suitCards = hand.filter(c => getCardSuit(c) === ledSuit);
    validCards = suitCards.length > 0 ? suitCards : hand;
  }
  
  let cardToPlay;
  
  // Use Neural AI if enabled and available
  if (useNeuralAI && aiIntegration) {
    try {
      cardToPlay = await aiIntegration.aiSelectCard(gameState, playerId, validCards);
      console.log(`Player ${playerId} (Neural AI) plays ${cardToPlay}`);
    } catch (error) {
      if (gameState !== activeGame) return;
      console.error('Error in neural AI card selection:', error);
      // Fallback to rule-based
      cardToPlay = ruleBasedCardSelection(playerId, validCards, ledSuit);
      console.log(`Player ${playerId} (Fallback) plays ${cardToPlay}`);
    }
  } else {
    // Rule-based AI
    cardToPlay = ruleBasedCardSelection(playerId, validCards, ledSuit);
    console.log(`Player ${playerId} (Rule-based) plays ${cardToPlay}`);
  }
  
  return cardToPlay;
}

function ruleBasedCardSelection(playerId, validCards, ledSuit) {
  const trickPoints = getTrickPoints(gameState.currentTrick);
  const partnerOdds = getPartnerOdds(gameState, playerId);
  const strategy = getPointsThresholdStrategy(playerId, partnerOdds);
  
  let cardToPlay;
  let reason = '';
  
  if (gameState.currentTrick.length === 0) {
    console.log(`\n--- TRICK ${gameState.trickHistory.length + 1} START ---`);
  }
  
  console.log(`Player ${playerId} analyzing (${validCards.length} valid cards, trick points: ${trickPoints}):`);
  console.log(`  Partnership points: ${strategy.myPoints}, Need: ${strategy.needPoints}`);
  
  if (strategy.shouldAvoidWinning && trickPoints >= 4) {
    const sorted = sortCardsByStrength(validCards, ledSuit);
    cardToPlay = sorted[sorted.length - 1];
    reason = `Avoiding high-value trick (${trickPoints}pts) - over threshold (${strategy.myPoints}pts)`;
    trackStrategy('lowValueTrickAvoid', playerId);
  } else if (strategy.playAggressive && trickPoints >= 10) {
    const winningCard = findCardThatTakesLead(playerId, validCards);
    if (winningCard) {
      cardToPlay = winningCard;
      reason = `Aggressively winning high-value trick (${trickPoints}pts) - need ${strategy.needPoints}pts`;
      trackStrategy('highValueTrickWin', playerId);
    }
  }
  
  if (!cardToPlay) {
    const sortedByValue = sortCardsByValue(validCards);
    const sortedByStrength = sortCardsByStrength(validCards, ledSuit);
    
    if (trickPoints >= 10) {
      const winningCard = findCardThatTakesLead(playerId, validCards);
      if (winningCard) {
        cardToPlay = winningCard;
        reason = `Winning valuable trick (${trickPoints}pts)`;
      } else {
        cardToPlay = sortedByValue[sortedByValue.length - 1];
        reason = `Can't win, dumping low card (${trickPoints}pts at stake)`;
      }
    } else if (trickPoints < 4) {
      cardToPlay = sortedByValue[sortedByValue.length - 1];
      reason = `Low-value trick (${trickPoints}pts) - playing low`;
    } else {
      cardToPlay = sortedByStrength[Math.floor(sortedByStrength.length / 2)];
      reason = `Medium trick (${trickPoints}pts) - playing medium strength`;
    }
  }
  
  if (!cardToPlay) {
    cardToPlay = validCards[0];
    reason = 'Fallback - playing first valid card';
  }

  const defaultCard = cardToPlay;
  let bestScore = scoreOpeningPlay(defaultCard, gameState, playerId, partnerOdds) + 0.2;
  for (const card of validCards) {
    const score = scoreOpeningPlay(card, gameState, playerId, partnerOdds);
    if (score > bestScore) {
      cardToPlay = card;
      bestScore = score;
    }
  }
  if (cardToPlay !== defaultCard) reason = 'Opening convention';
  
  console.log(`  Playing ${cardToPlay}: ${reason}`);
  
  return cardToPlay;
}

function startTrainingGame() {
  console.log(`\n=== Training Game ${gameState.trainingGamesCompleted + 1}/${gameState.trainingGamesTarget} ===`);
  
  const { beginnerMode, trainingGamesTarget, trainingGamesCompleted } = gameState;
  gameState = createGameState('training');
  Object.assign(gameState, { aiDelay: 0, trainingMode: true, beginnerMode, trainingGamesTarget, trainingGamesCompleted });

  startNewRound();
}

function sendSocket(ws, message) {
  if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(message));
}

function getPlayerNames() {
  const namedSeats = [...Object.values(gameState.players), ...seatTokens.values()]
    .filter(seat => seat.displayName);
  return Object.fromEntries(namedSeats.map(seat => [seat.id, seat.displayName]));
}

function broadcastTableStatus() {
  const connectedSeats = [...clients.keys()];
  const message = {
    type: 'TABLE_STATUS', connectedSeats, humanSeats: HUMAN_SEATS[tableMode],
    readySeats: [...readySeats], playerNames: getPlayerNames(),
    openingLeader: gameState.roundNumber === 0 ? determineLead() : null,
    started: gameState.roundNumber > 0, finished: gameState.gameOver
  };
  clients.forEach(ws => sendSocket(ws, message));
}

function sendTableSnapshot(playerId) {
  const { currentTrick, currentTurn, roundPoints, roundNumber, currentDealer,
    playerPositionMap, endgamePartnerships, blackQueensPlayed, gameOver } = gameState;
  sendToPlayer(playerId, {
    type: 'TABLE_SNAPSHOT',
    hand: gameState.players[playerId].hand,
    playerNames: getPlayerNames(),
    cardCounts: Object.fromEntries(PLAYER_IDS.map(id => [id, gameState.players[id].hand.length])),
    stars: Object.fromEntries(PLAYER_IDS.map(id => [id, gameState.players[id].stars])),
    turn: currentTrick.length === 4 || gameOver ? null : currentTurn,
    waitingForSoloDecision: gameState.waitingForSoloDecision && gameState.soloDecisionPlayer === playerId,
    remainingSuitCounts: roundNumber ? getRemainingSuitCounts() : null,
    lastTrick: gameState.trickHistory.at(-1) ?? null,
    currentTrick, roundPoints, roundNumber, currentDealer, playerPositionMap, endgamePartnerships, blackQueensPlayed,
    gameOver, aiDelay: gameState.aiDelay
  });
}

function resetTable() {
  clearTimeout(idleTimer);
  readySeats.clear();
  gameState = createGameState(tableMode);
  clients.forEach((ws, playerId) => sendTableSnapshot(playerId));
  broadcastTableStatus();
}

const HUMAN_NAMES = [
  'Alex', 'Amelia', 'Ava', 'Benjamin', 'Charlotte', 'Daniel', 'Ella', 'Emma',
  'Ethan', 'Grace', 'Henry', 'Isabella', 'Jack', 'James', 'Leo', 'Liam',
  'Lucas', 'Maya', 'Mia', 'Noah', 'Oliver', 'Olivia', 'Sam', 'Sophia',
  'David', 'Bern', 'Laur', 'Bruce', 'Wayne', 'Mike', 'Kath', 'Maddy'
];

function randomHumanName() {
  const taken = Object.values(getPlayerNames()).map(name => name.toLowerCase());
  const available = HUMAN_NAMES.filter(name => !taken.includes(name.toLowerCase()));
  return available[Math.floor(Math.random() * available.length)];
}

function joinTable(ws, { mode = 'solo', token }) {
  if (clients.get(ws.playerId) === ws) return;
  if (typeof mode !== 'string' || !Object.hasOwn(HUMAN_SEATS, mode)) return;

  const error = message => sendSocket(ws, { type: 'JOIN_ERROR', message });
  const gameInProgress = 'Game already in progress.\nPlease try again later.';
  if (tableMode && mode !== tableMode) {
    return error(gameState.roundNumber > 0 ? gameInProgress : 'This server already has a table in another mode.');
  }

  const resumedSeat = typeof token === 'string' ? seatTokens.get(token) : undefined;
  if (token !== undefined && !resumedSeat) {
    return error('Your previous seat has expired. Choose a game mode to join again.');
  }
  const availableSeats = HUMAN_SEATS[mode];
  const reservedIds = new Set([...seatTokens.values()].map(seat => seat.id));
  const playerId = resumedSeat?.id ?? availableSeats.find(id => !reservedIds.has(id));
  if (!playerId) return error(gameInProgress);

  if (tableMode === null) {
    tableMode = mode;
    gameState = createGameState(mode);
  }

  clearTimeout(idleTimer);
  const oldSocket = clients.get(playerId);
  const seatToken = resumedSeat ? token : randomUUID();
  if (!resumedSeat) seatTokens.set(seatToken, { id: playerId, displayName: randomHumanName() });
  ws.playerId = playerId;
  ws.seatToken = seatToken;
  clients.set(playerId, ws);
  if (oldSocket && oldSocket !== ws) oldSocket.close(4001, 'Seat reconnected');
  sendSocket(ws, { type: 'JOINED', mode, playerId, token: seatToken });
  sendTableSnapshot(playerId);
  if (mode === 'solo') {
    if (aiIntegration) {
      sendSocket(ws, { type: 'NEURAL_AI_STATS', stats: aiIntegration.getStats(), useNeuralAI });
    }
    const { gamesPlayed, strategies, playerStats } = aiLearning;
    sendSocket(ws, { type: 'LEARNING_STATS', stats: { gamesPlayed, strategies, playerStats } });
  }
  broadcastTableStatus();
  if (gameState.roundNumber > 0) queueAIAction();
}

function leaveTable(ws, intentional) {
  if (clients.get(ws.playerId) !== ws) return;
  clients.delete(ws.playerId);
  readySeats.delete(ws.playerId);
  if (intentional || gameState.roundNumber === 0) seatTokens.delete(ws.seatToken);

  if (intentional) {
    sendSocket(ws, { type: 'LEFT_TABLE' });
    delete ws.playerId;
    delete ws.seatToken;
    for (const [token, seat] of seatTokens) {
      if (!clients.has(seat.id)) seatTokens.delete(token);
    }
    if (!clients.size) tableMode = null;
    resetTable();
  } else {
    broadcastTableStatus();
    if (!clients.size) {
      if (gameState.roundNumber === 0) {
        tableMode = null;
        resetTable();
        return;
      }
      idleTimer = setTimeout(() => {
        seatTokens.clear();
        tableMode = null;
        resetTable();
      }, 30 * 60 * 1000);
    }
  }
}

function canAct(playerId) {
  return !gameState.gameOver && !gameState.trainingMode
    && gameState.currentTrick.length < 4 && gameState.currentTurn === playerId;
}

wss.on('connection', (ws) => {
  ws.alive = true;
  ws.on('pong', () => { ws.alive = true; });
  ws.on('error', () => ws.terminate());
  ws.on('message', (data) => {
    try {
      const message = JSON.parse(data);
      if (message.type === 'CONNECT') {
        joinTable(ws, message);
        return;
      }

      const playerId = ws.playerId;
      if (clients.get(playerId) !== ws) return;
      if (publicServer && !publicCommands.has(message.type)) return;
      if (tableMode !== 'solo' && !multiplayerCommands.includes(message.type)) return;

      switch (message.type) {
        case 'LEAVE_TABLE':
          leaveTable(ws, true);
          break;

        case 'SET_DISPLAY_NAME': {
          if (gameState.roundNumber !== 0 || typeof message.name !== 'string') break;
          const seat = seatTokens.get(ws.seatToken);
          const cleaned = message.name.replace(/[\p{Cc}\p{Bidi_Control}]/gu, '').replace(/\s+/g, ' ').trim();
          const displayName = Array.from(cleaned).slice(0, 24).join('').trimEnd();
          if (seat.displayName !== displayName) {
            seat.displayName = displayName;
            broadcastTableStatus();
          }
          break;
        }

        case 'SET_READY': {
          if (gameState.roundNumber !== 0 || gameState.trainingMode || typeof message.ready !== 'boolean') break;
          if (message.ready) readySeats.add(playerId);
          else readySeats.delete(playerId);
          if (HUMAN_SEATS[tableMode].every(id => clients.has(id) && readySeats.has(id))) {
            readySeats.clear();
            startNewRound();
          }
          broadcastTableStatus();
          break;
        }

        case 'MOVE': {
          const result = waitingForPlayers()
            ? { message: 'INVALID: Waiting for the missing player to reconnect' }
            : playCard(playerId, message.card);
          sendSocket(ws, { type: 'RESPONSE', message: result.message, canPlay: canAct(playerId) });
          break;
        }

        case 'SOLO_DECISION':
          if (!waitingForPlayers()
              && ['PLAY_SOLO', 'ANNOUNCE_SOLO'].includes(message.decision)) {
            handleSoloDecision(playerId, message.decision);
          } else {
            sendTableSnapshot(playerId);
          }
          break;

        case 'SET_AI_DELAY':
          if (Number.isInteger(message.delay) && message.delay >= 100 && message.delay <= 3000) {
            gameState.aiDelay = message.delay;
          }
          break;

        case 'SET_BEGINNER_MODE':
          gameState.beginnerMode = message.enabled === true;
          break;
          
        case 'PAUSE_GAME':
          gameState.gamePaused = true;
          broadcast('INFO', 'â¸ï¸ Game Paused');
          break;
          
        case 'RESUME_GAME':
          gameState.gamePaused = false;
          broadcast('INFO', 'â–¶ï¸ Game Resumed');
          queueAIAction();
          break;
          
        case 'TOGGLE_STEP_MODE':
          gameState.stepMode = message.enabled;
          if (gameState.stepMode) {
            gameState.gamePaused = false;
            broadcast('INFO', 'ðŸ‘£ Step Mode Enabled');
          } else {
            broadcast('INFO', 'â–¶ï¸ Step Mode Disabled');
            queueAIAction();
          }
          break;
          
        case 'STEP_NEXT':
          if (gameState.stepMode) queueAIAction(true);
          break;
          
        case 'TOGGLE_NEURAL_AI':
          useNeuralAI = message.enabled !== undefined ? message.enabled : !useNeuralAI;
          broadcast('INFO', `ðŸ§  Neural AI ${useNeuralAI ? 'ENABLED' : 'DISABLED'}`);
          console.log(`Neural AI toggled: ${useNeuralAI}`);
          break;
          
        case 'TRAIN_NEURAL_AI':
          if (aiIntegration) {
            aiIntegration.trainNow().then(loss => {
              if (loss !== null) {
                ws.send(JSON.stringify({
                  type: 'TRAINING_RESULT',
                  loss: loss
                }));
              }
            });
          }
          break;
          
        case 'SAVE_NEURAL_AI':
          if (aiIntegration) {
            aiIntegration.save().then(() => {
              ws.send(JSON.stringify({
                type: 'INFO',
                message: 'ðŸ’¾ Neural AI models saved'
              }));
            });
          }
          break;
          
        case 'START_TRAINING':
          const numGames = message.numGames || 100;
          gameState.trainingMode = true;
          gameState.trainingGamesTarget = numGames;
          gameState.trainingGamesCompleted = 0;
          
          console.log(`\nStarting training session: ${numGames} games`);
          startTrainingGame();
          
          ws.send(JSON.stringify({
            type: 'TRAINING_STARTED',
            numGames: numGames
          }));
          break;
          
        case 'STOP_TRAINING':
          gameState.trainingMode = false;
          console.log(`\nTraining stopped manually at ${gameState.trainingGamesCompleted}/${gameState.trainingGamesTarget} games`);
          updateStrategyWeights();
          saveLearningData();
          
          ws.send(JSON.stringify({
            type: 'TRAINING_STOPPED',
            stats: aiIntegration ? aiIntegration.getStats() : {
              gamesPlayed: aiLearning.gamesPlayed,
              strategies: aiLearning.strategies
            }
          }));
          break;
          
        case 'GET_LEARNING_STATS':
          const stats = aiIntegration ? aiIntegration.getStats() : {
            gamesPlayed: aiLearning.gamesPlayed,
            strategies: aiLearning.strategies,
            playerStats: aiLearning.playerStats
          };
          
          ws.send(JSON.stringify({
            type: 'LEARNING_STATS',
            stats: stats,
            neuralAI: useNeuralAI
          }));
          break;
          
        case 'RESET_LEARNING':
          aiLearning = {
            gamesPlayed: 0,
            strategies: {
              trumpFlush: { attempts: 0, wins: 0, weight: 1.0 },
              aggressivePlay: { attempts: 0, wins: 0, weight: 1.0 },
              conservativePlay: { attempts: 0, wins: 0, weight: 1.0 },
              partnerSignaling: { attempts: 0, wins: 0, weight: 1.0 },
              soloPlayDecision: { attempts: 0, wins: 0, weight: 1.0 },
              soloAnnounceDecision: { attempts: 0, wins: 0, weight: 1.0 },
              highValueTrickWin: { attempts: 0, wins: 0, weight: 1.0 },
              lowValueTrickAvoid: { attempts: 0, wins: 0, weight: 1.0 },
              thresholdAggression: { attempts: 0, wins: 0, weight: 1.0 },
              trumpSaving: { attempts: 0, wins: 0, weight: 1.0 }
            },
            situationalStats: {
              leadingWithTrump: { attempts: 0, tricksWon: 0 },
              leadingWithAce: { attempts: 0, tricksWon: 0 },
              partnerWinning: { attempts: 0, tricksSaved: 0 },
              closeToThreshold: { attempts: 0, thresholdsReached: 0 }
            },
            playerStats: {
              1: { gamesPlayed: 0, stars: 0, roundsWon: 0 },
              2: { gamesPlayed: 0, stars: 0, roundsWon: 0 },
              3: { gamesPlayed: 0, stars: 0, roundsWon: 0 },
              4: { gamesPlayed: 0, stars: 0, roundsWon: 0 }
            }
          };
          saveLearningData();
          
          ws.send(JSON.stringify({
            type: 'LEARNING_RESET',
            message: 'AI learning data reset'
          }));
          break;
          
        case 'NEW_GAME':
          if (!gameState.gameOver || waitingForPlayers()) break;
          resetTable();
          break;
      }
    } catch (error) {
      console.error('Error handling message:', error);
    }
  });

  ws.on('close', () => leaveTable(ws, false));
});

const heartbeat = setInterval(() => {
  for (const ws of wss.clients) {
    if (!ws.alive) {
      ws.terminate();
    } else if (ws.readyState === WebSocket.OPEN) {
      ws.alive = false;
      ws.ping();
    }
  }
}, 20000);
wss.on('close', () => clearInterval(heartbeat));

setInterval(() => {
  if (aiLearning.gamesPlayed % 10 === 0 && aiLearning.gamesPlayed > 0) {
    saveLearningData();
  }
  if (tableMode !== 'human' && aiIntegration && useNeuralAI) {
    // Periodic save of neural network
    aiIntegration.save().catch(err => console.error('Auto-save error:', err));
  }
}, 60000);
