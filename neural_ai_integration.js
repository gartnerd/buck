// SPDX-License-Identifier: GPL-3.0-only

/**
 * Enhanced Neural AI Integration for Buck Card Game
 * Phase 2: Significantly improved reward shaping with emphasis on threshold awareness
 */

class EnhancedNeuralAIIntegration {
  constructor(neuralAI) {
    this.ai = neuralAI;
    this.episodeExperiences = { 1: [], 2: [], 3: [], 4: [] };
    this.roundStartState = {};
    this.previousTrickState = { 1: {}, 2: {}, 3: {}, 4: {} };
  }

  onRoundStart(gameState) {
    this.ai.heuristics.resetRound();
    for (let pid = 1; pid <= 4; pid++) {
      this.episodeExperiences[pid] = [];
      this.previousTrickState[pid] = {
        partnershipPoints: this.ai.getPartnershipPoints(gameState, pid),
        opponentPoints: 120 - this.ai.getPartnershipPoints(gameState, pid)
      };
    }
    
    this.roundStartState = JSON.parse(JSON.stringify({
      stars: Object.fromEntries(
        Object.entries(gameState.players).map(([id, p]) => [id, p.stars])
      )
    }));
  }

  async aiSelectCard(gameState, playerId, validCards) {
    const state = this.ai.encodeState(gameState, playerId);
    const card = await this.ai.selectCard(gameState, playerId, validCards);
    
    this.ai.heuristics.cardPlayed(card);
    
    this.episodeExperiences[playerId].push({
      state,
      action: card,
      gameState: JSON.parse(JSON.stringify(gameState)),
      trickNumber: gameState.trickHistory.length,
      roundPoints: { ...gameState.roundPoints },
      previousPartnershipPoints: this.previousTrickState[playerId].partnershipPoints,
      previousOpponentPoints: this.previousTrickState[playerId].opponentPoints
    });
    
    return card;
  }

  /**
   * SIGNIFICANTLY ENHANCED: Calculate much smarter trick rewards with strong threshold awareness
   */
  calculateTrickReward(gameState, playerId, winner, trickPoints) {
    const partnerId = this.ai.getPartnerId(gameState, playerId);
    const isMyTrick = (winner === playerId || winner === partnerId);
    const partnershipPoints = this.ai.getPartnershipPoints(gameState, playerId);
    const oppPoints = 120 - partnershipPoints;
    
    // Get previous state for this player
    const prevState = this.previousTrickState[playerId];
    const prevPartnershipPoints = prevState.partnershipPoints || 0;
    const prevOppPoints = prevState.opponentPoints || 0;
    
    let reward = 0;
    
    // 1. Base reward structure - progressive based on trick value
    if (isMyTrick) {
      // Progressive rewards for winning valuable tricks
      if (trickPoints >= 20) reward = 1.5;       // Excellent trick
      else if (trickPoints >= 15) reward = 1.0;  // Very good trick
      else if (trickPoints >= 10) reward = 0.6;  // Good trick
      else if (trickPoints >= 5) reward = 0.3;   // Decent trick
      else reward = 0.1;                         // Low value but still ours
      
      // CRITICAL: Immediate threshold crossing bonuses
      // These are the most important rewards in the game!
      
      // Crossed 60 threshold (securing at least 1 star)
      if (prevPartnershipPoints < 60 && partnershipPoints >= 60) {
        reward += 3.0;
        this.ai.stats.thresholdCrossings.gained++;
        if (this.ai.diagnosticMode) {
          console.log(`  THRESHOLD: Player ${playerId} crossed 60! (+3.0 reward)`);
        }
      }
      
      // Crossed 90 threshold (securing 2 stars)
      if (prevPartnershipPoints < 90 && partnershipPoints >= 90) {
        reward += 5.0;
        this.ai.stats.thresholdCrossings.gained++;
        if (this.ai.diagnosticMode) {
          console.log(`  THRESHOLD: Player ${playerId} crossed 90! (+5.0 reward)`);
        }
      }
      
      // Perfect game (solo only)
      if (prevPartnershipPoints < 120 && partnershipPoints >= 120) {
        reward += 8.0;
        if (this.ai.diagnosticMode) {
          console.log(`  PERFECT: Player ${playerId} reached 120! (+8.0 reward)`);
        }
      }
      
      // Near-threshold strategic bonus
      const tricksRemaining = 8 - gameState.trickHistory.length;
      if (tricksRemaining <= 3) {
        // Close to 60 and getting closer
        if (partnershipPoints >= 50 && partnershipPoints < 60) {
          reward += 0.5;
        }
        // Close to 90 and getting closer
        if (partnershipPoints >= 80 && partnershipPoints < 90) {
          reward += 0.8;
        }
      }
      
      // Early accumulation bonus (building for later)
      if (trickPoints >= 20 && partnershipPoints < 40 && gameState.trickHistory.length <= 3) {
        reward += 0.3; // Good early points
      }
      
    } else {
      // Opponent won the trick
      
      // Graduated penalties based on trick value
      if (trickPoints >= 20) reward = -1.5;      // Major loss
      else if (trickPoints >= 15) reward = -1.0; // Significant loss
      else if (trickPoints >= 10) reward = -0.6; // Moderate loss
      else if (trickPoints >= 5) reward = -0.2;  // Minor loss
      else reward = 0.05;                        // Small reward for forcing opponent to take junk
      
      // CRITICAL: Heavy penalties if opponent crosses threshold
      
      // Opponent crossed 60
      if (prevOppPoints < 60 && oppPoints >= 60) {
        reward -= 3.0;
        this.ai.stats.thresholdCrossings.missed++;
        if (this.ai.diagnosticMode) {
          console.log(`  OPPONENT THRESHOLD: Opponent crossed 60! (-3.0 penalty)`);
        }
      }
      
      // Opponent crossed 90
      if (prevOppPoints < 90 && oppPoints >= 90) {
        reward -= 5.0;
        this.ai.stats.thresholdCrossings.missed++;
        if (this.ai.diagnosticMode) {
          console.log(`  OPPONENT THRESHOLD: Opponent crossed 90! (-5.0 penalty)`);
        }
      }
      
      // Penalty if opponent approaching threshold
      if (oppPoints >= 50 && oppPoints < 60) {
        reward -= 0.3;
      }
      if (oppPoints >= 80 && oppPoints < 90) {
        reward -= 0.5;
      }
    }
    
    // 2. Endgame urgency multiplier
    const tricksRemaining = 8 - gameState.trickHistory.length;
    if (tricksRemaining <= 3) {
      reward *= 1.5; // Last few tricks are more important
    }
    if (tricksRemaining <= 1) {
      reward *= 2.0; // Final trick is critical
    }
    
    // 3. Critical endgame situation detection
    if (tricksRemaining <= 2) {
      const pointsNeeded60 = Math.max(0, 61 - partnershipPoints);
      const pointsNeeded90 = Math.max(0, 91 - partnershipPoints);
      
      // Bonus if we won exactly what we needed
      if (isMyTrick && pointsNeeded60 > 0 && pointsNeeded60 <= trickPoints && partnershipPoints >= 60) {
        reward += 1.5; // Clutch play to reach 60!
      }
      if (isMyTrick && pointsNeeded90 > 0 && pointsNeeded90 <= trickPoints && partnershipPoints >= 90) {
        reward += 2.5; // Clutch play to reach 90!
      }
      
      // Penalty if we needed points but lost the trick
      if (!isMyTrick && pointsNeeded60 > 0 && pointsNeeded60 <= trickPoints) {
        reward -= 1.0; // Lost the trick that could have secured threshold
      }
    }
    
    // 4. Defensive play rewards
    if (!isMyTrick && oppPoints >= 60 && partnershipPoints > oppPoints) {
      reward += 0.2; // Successfully defending our lead
    }
    
    // 5. Solo play adjustments
    if (gameState.soloPlayer === playerId || gameState.soloPlayer === partnerId) {
      reward *= 1.5; // Higher stakes in solo
    }
    
    // 6. Partnership coordination bonus
    if (isMyTrick && winner === partnerId && trickPoints >= 10) {
      reward += 0.2; // Slight bonus for helping partner get points
    }
    
    // Update previous state for next trick
    this.previousTrickState[playerId] = {
      partnershipPoints: partnershipPoints,
      opponentPoints: oppPoints
    };
    
    return reward;
  }

  onTrickComplete(gameState, winner, trickPoints) {
    for (let pid = 1; pid <= 4; pid++) {
      const experiences = this.episodeExperiences[pid];
      if (experiences.length === 0) continue;
      
      const lastExp = experiences[experiences.length - 1];
      
      // Only assign reward to the most recent action in this trick
      if (lastExp.trickNumber === gameState.trickHistory.length - 1) {
        const reward = this.calculateTrickReward(gameState, pid, winner, trickPoints);
        lastExp.immediateReward = reward;
        
        if (this.ai.diagnosticMode && Math.abs(reward) > 0.5) {
          console.log(`  Player ${pid} immediate reward: ${reward.toFixed(2)}`);
        }
      }
    }
  }

  async onRoundEnd(gameState) {
    const finalStars = {};
    const starGains = {};
    
    for (let pid = 1; pid <= 4; pid++) {
      finalStars[pid] = gameState.players[pid].stars;
      starGains[pid] = finalStars[pid] - this.roundStartState.stars[pid];
    }
    
    // Process experiences for each player
    for (let pid = 1; pid <= 4; pid++) {
      const experiences = this.episodeExperiences[pid];
      if (experiences.length === 0) continue;
      
      const partnerId = this.ai.getPartnerId(gameState, pid);
      const myStarGain = starGains[pid];
      const partnerStarGain = partnerId ? starGains[partnerId] : 0;
      const totalGain = myStarGain + partnerStarGain;
      
      // Enhanced final reward based on stars gained
      let finalReward = 0;
      if (totalGain === 0) finalReward = -2.0;      // Increased penalty for no stars
      else if (totalGain === 1) finalReward = 3.0;   // Increased reward for 1 star
      else if (totalGain === 2) finalReward = 7.0;   // Increased reward for 2 stars
      else if (totalGain === 3) finalReward = 12.0;  // Increased reward for 3 stars (solo)
      else if (totalGain >= 4) finalReward = 15.0;   // Increased reward for 4 stars (perfect solo)
      
      // Points-based component (secondary to stars)
      const partnershipPoints = this.ai.getPartnershipPoints(gameState, pid);
      const pointsReward = (partnershipPoints - 60) / 60; // Normalized reward for going over threshold
      
      const combinedReward = finalReward + (pointsReward * 0.3);
      
      // Distribute rewards to all experiences with temporal credit assignment
      for (let i = 0; i < experiences.length; i++) {
        const exp = experiences[i];
        const isLastAction = (i === experiences.length - 1);
        
        // Get immediate reward (from trick completion)
        const immediateReward = exp.immediateReward || 0;
        
        // Discount factor for temporal credit assignment
        const discountFactor = Math.pow(0.95, experiences.length - i - 1);
        
        // Combine immediate and final rewards
        const totalReward = immediateReward + (combinedReward * discountFactor * 0.25);
        
        let nextState = null;
        let done = false;
        
        if (i < experiences.length - 1) {
          nextState = experiences[i + 1].state;
        } else {
          done = true;
        }
        
        this.ai.storeExperience({
          state: exp.state,
          action: exp.action,
          reward: totalReward,
          nextState: nextState,
          done: done
        });
      }
    }
  }

  async onGameEnd(gameState) {
    const finalRewards = {};
    
    for (let pid = 1; pid <= 4; pid++) {
      const stars = gameState.players[pid].stars;
      
      // Game-end rewards
      if (stars >= 10) {
        finalRewards[pid] = 15; // Major reward for winning
      } else {
        finalRewards[pid] = -8; // Significant penalty for losing (getting "bucked")
      }
    }
    
    await this.ai.updateAfterGame(finalRewards);
    
    return finalRewards;
  }

  async decideSolo(gameState, playerId) {
    const hand = gameState.players[playerId].hand;
    const decision = await this.ai.decideSolo(hand, gameState, playerId);
    
    const actualDecision = decision === 'PLAY_SOLO' ? 'play' : 'announce';
    this.ai.stats.soloDecisions[actualDecision]++;
    
    return decision;
  }

  onSoloOutcome(playerId, decision, won) {
    const decisionType = decision === 'PLAY_SOLO' ? 'play' : 'announce';
    if (won) {
      const key = decisionType + 'Wins';
      this.ai.stats.soloDecisions[key]++;
    }
  }

  getStats() {
    return this.ai.getStats();
  }

  async save() {
    await this.ai.saveModels();
  }

  async trainNow() {
    if (this.ai.experienceBuffer.length >= this.ai.minBufferSize) {
      console.log('\nManual training initiated...');
      const loss = await this.ai.train();
      console.log(`Training complete - Loss: ${loss.toFixed(4)}`);
      return loss;
    } else {
      console.log(`Not enough experiences (${this.ai.experienceBuffer.length}/${this.ai.minBufferSize})`);
      return null;
    }
  }
}

module.exports = EnhancedNeuralAIIntegration;
