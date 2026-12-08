// SPDX-License-Identifier: GPL-3.0-only

const { TRUMP_CARDS, CARD_VALUES, isTrumpCard, getCardSuit, getLeadingPlay } = require('./buck_card_rules');

const BLACK_QUEENS = ['QC', 'QS'];
// Relative evidence for voluntary leads. Even the strongest signal can be a bluff.
const POINT_TRUMP_SIGNAL = { AD: 4, TD: 4, KD: 2.5, JD: 1.5, JH: 1.5, JS: 1.5, JC: 1.5 };

function isFirstDealWithHiddenTeams(gameState) {
  return gameState.roundNumber === 1 && !gameState.endgameActive && gameState.soloPlayer == null;
}

function isRegularAce(card) {
  return card[0] === 'A' && !isTrumpCard(card);
}

function getOpeningExchange(gameState) {
  const history = gameState.trickHistory;
  const firstTrick = history[0];
  const lead = (firstTrick?.cards ?? gameState.currentTrick)[0];
  const queenWinner = firstTrick?.cards.find(play =>
    play.playerId === firstTrick.winner && play.playerId !== lead.playerId && BLACK_QUEENS.includes(play.card));
  const returnLead = queenWinner && (history[1]?.cards ?? gameState.currentTrick)[0];
  return { lead, queenWinner, returnLead };
}

function getPartnerOdds(gameState, playerId) {
  const ids = Object.keys(gameState.players).map(Number);
  if (gameState.endgameActive) {
    const team = Object.values(gameState.endgamePartnerships).find(team => team.includes(playerId));
    return Object.fromEntries(team.filter(id => id !== playerId).map(id => [id, 1]));
  }
  if (gameState.soloPlayer != null) {
    if (!gameState.soloPartnerFound) return {};
    const team = [gameState.soloPlayer, gameState.soloPartner];
    const partner = ids.find(id => id !== playerId && team.includes(id) === team.includes(playerId));
    return { [partner]: 1 };
  }

  const hand = gameState.players[playerId].hand;
  const possibleOwners = Object.fromEntries(BLACK_QUEENS.map(queen => {
    const revealed = gameState.blackQueensPlayed[queen];
    if (revealed != null) return [queen, [revealed]];
    if (hand.includes(queen)) return [queen, [playerId]];
    return [queen, ids.filter(id => id !== playerId && !gameState.playerVoids[id].includes('TRUMP'))];
  }));

  const { lead, queenWinner, returnLead } = isFirstDealWithHiddenTeams(gameState) ? getOpeningExchange(gameState) : {};
  const weights = {};
  let total = 0;
  for (const clubs of possibleOwners.QC) {
    for (const spades of possibleOwners.QS) {
      if (clubs === spades) continue;
      const queenTeam = [clubs, spades];
      const partner = ids.find(id => id !== playerId && queenTeam.includes(id) === queenTeam.includes(playerId));
      let weight = 1;
      if (lead && queenTeam.includes(lead.playerId)) {
        weight = POINT_TRUMP_SIGNAL[lead.card] ?? 1;
        if (queenWinner && returnLead?.playerId === queenWinner.playerId && POINT_TRUMP_SIGNAL[returnLead.card]) {
          weight *= 2;
        }
      } else if (lead && isRegularAce(lead.card)) {
        weight = 4;
      }
      weights[partner] = (weights[partner] ?? 0) + weight;
      total += weight;
    }
  }
  return Object.fromEntries(Object.entries(weights).map(([id, weight]) => [id, weight / total]));
}

function pointLeadBonus(card) {
  // Prefer A♦, 10♦ and K♦. Among jacks, spend the one with the lowest rank.
  if (!POINT_TRUMP_SIGNAL[card]) return 0;
  return POINT_TRUMP_SIGNAL[card] / 4 + CARD_VALUES[card[0]] / 100 + TRUMP_CARDS.indexOf(card) / 1000;
}

function scoreOpeningPlay(card, gameState, playerId, partnerOdds) {
  const { currentTrick, trickHistory } = gameState;
  if (!isFirstDealWithHiddenTeams(gameState) || trickHistory.length > 1) return 0;

  const hand = gameState.players[playerId].hand;
  const queen = hand.find(card => BLACK_QUEENS.includes(card));
  if (!trickHistory.length && !currentTrick.length) {
    if (queen) return pointLeadBonus(card);
    if (!isRegularAce(card)) return 0;
    const suitLength = hand.filter(held => getCardSuit(held) === getCardSuit(card)).length;
    return suitLength <= 3 ? (5 - suitLength) / 4 : 0;
  }

  const { lead, queenWinner, returnLead } = getOpeningExchange(gameState);
  const confidence = partnerOdds[lead.playerId] ?? 0;
  const winningPlay = getLeadingPlay([...currentTrick, { playerId, card }]);
  if (!trickHistory.length) {
    if (card === queen && POINT_TRUMP_SIGNAL[lead.card] && winningPlay.playerId === playerId) {
      // Q♠ can still be overtaken if Q♣ is unaccounted for and someone has yet to play.
      const exposed = queen === 'QS' && currentTrick.length < 3 && gameState.blackQueensPlayed.QC == null;
      return Math.max(0, confidence - (exposed ? 0.35 : 0.15)) * 2;
    }
    if (!queen && isRegularAce(lead.card) && currentTrick.length === 3 && winningPlay.playerId === lead.playerId) {
      return (confidence - 0.5) * CARD_VALUES[card[0]] / 7;
    }
    return 0;
  }

  if (!queenWinner || !POINT_TRUMP_SIGNAL[lead.card]) return 0;
  if (!currentTrick.length && queenWinner.playerId === playerId) {
    return pointLeadBonus(card) * Math.max(0, confidence - 0.25) * 2;
  }
  if (lead.playerId === playerId && returnLead?.playerId === queenWinner.playerId && POINT_TRUMP_SIGNAL[returnLead.card]
      && card === queen && winningPlay.playerId === playerId) {
    return 1.5;
  }
  return 0;
}

module.exports = { getPartnerOdds, scoreOpeningPlay };
