// SPDX-License-Identifier: GPL-3.0-only

/**
 * Buck Card Game Heuristics Module
 * Implements expert strategies as guidance for neural network learning
 */

const { TRUMP_CARDS, CARD_VALUES, getLeadingPlay } = require('./buck_card_rules');
const CARD_RANKS = { 'A': 13, 'K': 12, 'Q': 11, 'J': 10, 'T': 9, '9': 8, '8': 7, '7': 6 };

class BuckHeuristics {
  constructor() {
    // Track cards played during the round
    this.playedCards = new Set();
  }

  /**
   * Reset tracking at the start of each round
   */
  resetRound() {
    this.playedCards = new Set();
  }

  /**
   * Update tracking when a card is played
   */
  cardPlayed(card) {
    this.playedCards.add(card);
  }

  /**
   * HEURISTIC 2: Card Counting and Trump Conservation
   * Avoid unnecessary trumping when high cards have been played
   */
  getTrumpConservationBonus(card, gameState, playerId) {
    const currentTrick = gameState.currentTrick || [];
    if (currentTrick.length === 0) return 0; // Not applicable when leading
    
    const isTrump = TRUMP_CARDS.includes(card);
    if (!isTrump) return 0;
    
    const leadCard = currentTrick[0].card;
    const leadSuit = TRUMP_CARDS.includes(leadCard) ? 'trump' : leadCard[1];
    
    // If this is a regular suit trick
    if (leadSuit !== 'trump') {
      const suit = leadCard[1];
      
      // Check if high cards of this suit have been played
      const highCardsPlayed = this.countHighCardsPlayedInSuit(suit);
      const totalHighCards = this.getTotalHighCardsInSuit(suit);
      
      // If most high cards are gone, we might not need to trump
      if (highCardsPlayed >= totalHighCards - 1) {
        // Check if we can follow suit instead
        const hand = gameState.players[playerId].hand;
        const canFollowSuit = hand.some(c => !TRUMP_CARDS.includes(c) && c[1] === suit);
        
        if (canFollowSuit) {
          return -0.2; // Penalty for unnecessary trumping
        }
      }
    }
    
    return 0;
  }

  /**
   * HEURISTIC 3: Multi-card Suit Safety
   * Be cautious playing high-value cards when you have 3+ of a suit
   */
  getMultiCardSuitCaution(card, gameState, playerId) {
    if (TRUMP_CARDS.includes(card)) return 0; // Only for regular suits
    
    const hand = gameState.players[playerId].hand;
    const isLeading = (gameState.currentTrick || []).length === 0;
    
    if (!isLeading) return 0; // Only applies when leading
    
    const suit = card[1];
    const suitCount = hand.filter(c => !TRUMP_CARDS.includes(c) && c[1] === suit).length;
    const cardValue = CARD_VALUES[card[0]] || 0;
    
    // If we have 3+ of this suit and are playing a high-value card
    if (suitCount >= 3 && cardValue >= 10) {
      // Check how many trump cards have been played
      const trumpPlayed = this.countTrumpCardsPlayed();
      const totalTrump = 14;
      const trumpRemaining = totalTrump - trumpPlayed;
      
      // High risk if lots of trump remain in other players' hands
      if (trumpRemaining >= 6) {
        return -0.4; // Penalty for risky high-value lead
      } else if (trumpRemaining >= 3) {
        return -0.2; // Moderate penalty
      }
    }
    
    return 0;
  }

  /**
   * HEURISTIC 4: Point Conservation
   * Only play point cards when likely to win the trick
   */
  getPointConservationBonus(card, gameState, playerId) {
    const cardValue = CARD_VALUES[card[0]] || 0;
    if (cardValue === 0) return 0; // No points to conserve
    
    const currentTrick = gameState.currentTrick || [];
    const isLeading = currentTrick.length === 0;
    
    // When following, check if we're likely to win
    if (!isLeading) {
      const canWinTrick = getLeadingPlay([...currentTrick, { playerId, card }]).playerId === playerId;
      
      if (!canWinTrick && cardValue >= 10) {
        return -0.5; // Strong penalty for wasting high-value points
      } else if (!canWinTrick && cardValue >= 4) {
        return -0.3; // Moderate penalty for wasting points
      }
    }
    
    // When leading with points, ensure we have good cards to protect them
    if (isLeading && cardValue >= 10) {
      const hand = gameState.players[playerId].hand;
      const hasTrumpProtection = hand.some(c => TRUMP_CARDS.includes(c) && 
                                              ['Q', 'J', 'A', 'T'].includes(c[0]));
      
      if (!hasTrumpProtection) {
        return -0.3; // Penalty for unprotected high-value lead
      }
    }
    
    return 0;
  }

  /**
   * HEURISTIC 5: Solo Announcement Partnership Strategy
   * When someone announces both black queens, play to become partner
   */
  getSoloPartnershipBonus(card, gameState, playerId) {
    // Check if solo was announced and partner not yet found
    if (!gameState.soloAnnounced || gameState.soloPartnerFound) return 0;
    if (gameState.soloPlayer === playerId) return 0; // We are the solo player
    
    const isLeading = (gameState.currentTrick || []).length === 0;
    if (!isLeading) return 0; // Only applies when leading
    
    const isTrump = TRUMP_CARDS.includes(card);
    const cardRank = CARD_RANKS[card[0]] || 0;
    const cardValue = CARD_VALUES[card[0]] || 0;
    
    // Strategy 1: Play non-trump Ace (best option)
    if (!isTrump && card[0] === 'A') {
      return 0.8; // Strong bonus for non-trump Ace
    }
    
    // Strategy 2: Play high-ranked trump (QD, QH)
    if (isTrump && (card === 'QH' || card === 'QD')) {
      return 0.5; // Good bonus for high trump
    }
    
    // Strategy 3: Any high-ranked card is better than low
    if (cardRank >= 11 || cardValue >= 10) {
      return 0.3; // Moderate bonus for high cards
    }
    
    // Penalty for playing low cards when trying to become partner
    if (cardRank <= 8 && cardValue < 4) {
      return -0.4; // Penalty for low cards
    }
    
    return 0;
  }

  /**
   * HEURISTIC 5b: Solo Player Leading Strategy
   * Solo player should lead with high-value cards since partner will take them
   */
  getSoloLeaderBonus(card, gameState, playerId) {
    if (gameState.soloPlayer !== playerId) return 0;
    if (!gameState.soloAnnounced || gameState.soloPartnerFound) return 0;
    
    const isLeading = (gameState.currentTrick || []).length === 0;
    if (!isLeading) return 0;
    
    const cardValue = CARD_VALUES[card[0]] || 0;
    
    // Solo player should lead with high-value cards
    if (cardValue >= 10) {
      return 0.6; // Bonus for leading with valuable cards
    }
    
    return 0;
  }

  /**
   * HEURISTIC 6: Don't Waste Both Black Queens in Same Trick
   * Playing both QC and QS in the same trick wastes a powerful trump card
   * This should almost never be done unless forced by suit rules
   */
  getBlackQueenWastePenalty(card, gameState, playerId) {
    // Only applies if playing a black queen
    if (card !== 'QC' && card !== 'QS') return 0;
    
    const currentTrick = gameState.currentTrick || [];
    
    // Check if the other black queen has already been played in this trick
    const otherBlackQueen = card === 'QC' ? 'QS' : 'QC';
    const otherQueenPlayed = currentTrick.some(play => play.card === otherBlackQueen);
    
    if (otherQueenPlayed) {
      // The other black queen is already in this trick
      const hand = gameState.players[playerId].hand;
      
      // Check if we're forced to play this card (following suit)
      const isLeading = currentTrick.length === 0;
      
      if (isLeading) {
        // Leading - we have full choice, so this is a terrible move
        return -2.0; // HUGE penalty for wasting both black queens
      } else {
        // Following - check if we have non-trump alternatives
        const leadCard = currentTrick[0].card;
        const leadSuit = TRUMP_CARDS.includes(leadCard) ? 'trump' : leadCard[1];
        
        if (leadSuit === 'trump') {
          // Trump led - we must play trump, but can we play something else?
          const otherTrump = hand.filter(c => TRUMP_CARDS.includes(c) && c !== card);
          
          if (otherTrump.length > 0) {
            // We have other trump options - strong penalty
            return -1.5; // Strong penalty for choosing to waste black queen
          } else {
            // Only trump we have - minor penalty (could have avoided this situation)
            return -0.3; // Small penalty for poor planning
          }
        } else {
          // Regular suit led - if we can follow suit, huge penalty for trumping with black queen
          const canFollowSuit = hand.some(c => !TRUMP_CARDS.includes(c) && c[1] === leadSuit);
          
          if (canFollowSuit) {
            // We can follow suit but choosing to trump with black queen - huge penalty
            return -2.0; // HUGE penalty for unnecessary waste
          } else {
            // We must trump - check if we have other trump
            const otherTrump = hand.filter(c => TRUMP_CARDS.includes(c) && c !== card);
            
            if (otherTrump.length > 0) {
              // Have other trump options - strong penalty
              return -1.5; // Strong penalty
            } else {
              // Only trump we have - minor penalty
              return -0.3; // Small penalty
            }
          }
        }
      }
    }
    
    return 0; // No penalty if other black queen not in trick
  }

  /**
   * Calculate combined heuristic score for a card
   */
  getHeuristicScore(card, gameState, playerId) {
    let score = 0;
    
    score += this.getTrumpConservationBonus(card, gameState, playerId);
    score += this.getMultiCardSuitCaution(card, gameState, playerId);
    score += this.getPointConservationBonus(card, gameState, playerId);
    score += this.getSoloPartnershipBonus(card, gameState, playerId);
    score += this.getSoloLeaderBonus(card, gameState, playerId);
    score += this.getBlackQueenWastePenalty(card, gameState, playerId);
    
    return score;
  }

  /**
   * Get heuristic-adjusted Q-values for all valid cards
   */
  adjustQValues(qValues, validCards, gameState, playerId, cardToIndex) {
    const adjusted = [...qValues];
    
    validCards.forEach(card => {
      const idx = cardToIndex[card];
      const heuristicScore = this.getHeuristicScore(card, gameState, playerId);
      
      // Add heuristic bonus to Q-value
      // Scale factor controls how much heuristics influence decisions
      const scaleFactor = 0.5; // Moderate influence
      adjusted[idx] += heuristicScore * scaleFactor;
    });
    
    return adjusted;
  }

  // Helper methods

  countHighCardsPlayedInSuit(suit) {
    const highCards = ['A' + suit, 'T' + suit, 'K' + suit];
    return highCards.filter(card => this.playedCards.has(card)).length;
  }

  getTotalHighCardsInSuit(suit) {
    return 3; // A, T, K for each suit
  }

  countTrumpCardsPlayed() {
    return TRUMP_CARDS.filter(card => this.playedCards.has(card)).length;
  }

}

module.exports = BuckHeuristics;
