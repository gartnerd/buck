// SPDX-License-Identifier: GPL-3.0-only

const TRUMP_CARDS = ['QC', 'QS', 'QH', 'QD', 'JC', 'JS', 'JH', 'JD', 'AD', 'TD', 'KD', '9D', '8D', '7D'];
const REGULAR_SUITS = {
  C: ['AC', 'KC', 'TC', '9C', '8C', '7C'],
  S: ['AS', 'KS', 'TS', '9S', '8S', '7S'],
  H: ['AH', 'KH', 'TH', '9H', '8H', '7H']
};
const CARD_VALUES = { A: 11, T: 10, K: 4, Q: 3, J: 2, 9: 0, 8: 0, 7: 0 };

function isTrumpCard(card) {
  return TRUMP_CARDS.includes(card);
}

function getCardSuit(card) {
  return isTrumpCard(card) ? 'TRUMP' : card[1];
}

function getLeadingPlay(trick) {
  if (!trick.length) return null;

  const ledSuit = getCardSuit(trick[0].card);
  const trump = trick.filter(play => isTrumpCard(play.card));
  const contenders = trump.length ? trump : trick.filter(play => getCardSuit(play.card) === ledSuit);
  const ranking = trump.length ? TRUMP_CARDS : REGULAR_SUITS[ledSuit];
  return contenders.reduce((best, play) => ranking.indexOf(play.card) < ranking.indexOf(best.card) ? play : best);
}

module.exports = { TRUMP_CARDS, REGULAR_SUITS, CARD_VALUES, isTrumpCard, getCardSuit, getLeadingPlay };
