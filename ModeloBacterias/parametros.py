#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parâmetros Biológicos para Modelagem de Crescimento de Staphylococcus aureus
Autor: Luiz Tiago Wilcke

Este módulo contém as constantes fisiológicas e biológicas utilizadas
no modelo estocástico de crescimento bacteriano.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np

# =============================================================================
# CONSTANTES FÍSICAS E BIOLÓGICAS
# =============================================================================

# Parâmetros do hospedeiro (humano de 60 kg)
PESO_CORPORAL_KG = 60.0
VOLUME_SANGUINEO_L = 0.07 * PESO_CORPORAL_KG  # ~7% do peso corporal
VOLUME_SANGUINEO_ML = VOLUME_SANGUINEO_L * 1000

# Parâmetros de Staphylococcus aureus
TEMPO_DUPLICACAO_MIN = 30.0  # Tempo de duplicação típico em condições ótimas
TEMPO_DUPLICACAO_H = TEMPO_DUPLICACAO_MIN / 60.0
TAXA_CRESCIMENTO_INTRINSECA = np.log(2) / TEMPO_DUPLICACAO_H  # r = ln(2) / T_d

# Capacidade de carga (depende do tecido/local de infecção)
CAPACIDADE_CARGA_SANGUE = 1e9  # UFC em bacteremia severa
CAPACIDADE_CARGA_PELE = 1e12   # UFC em infecção cutânea extensa
CAPACIDADE_CARGA_OSSO = 1e8   # UFC em osteomielite

# Parâmetros estocásticos
VOLATILIDADE_BAIXA = 0.1
VOLATILIDADE_MEDIA = 0.2
VOLATILIDADE_ALTA = 0.3

# Parâmetros de resposta imune (opcional)
TAXA_FAGOCITOSE_NEUTROFILO = 0.01  # Taxa de eliminação por neutrófilo (h⁻¹)
CONTAGEM_NEUTROFILOS_NORMAL = 4e9  # Neutrófilos/L de sangue (normal)


@dataclass
class ParametrosSimulacao:
    """
    Classe de configuração para os parâmetros da simulação.
    
    Atributos:
        populacao_inicial: População bacteriana inicial (UFC)
        taxa_crescimento: Taxa de crescimento intrínseca (h⁻¹)
        capacidade_carga: Capacidade máxima do ambiente (UFC)
        volatilidade: Intensidade do ruído estocástico
        tempo_final: Tempo total de simulação (horas)
        passo_tempo: Tamanho do passo de tempo Δt (horas)
        num_trajetorias: Número de trajetórias Monte Carlo
        semente_aleatoria: Semente para reprodutibilidade
    """
    populacao_inicial: float = 1e4  # UFC - início de infecção típico
    taxa_crescimento: float = TAXA_CRESCIMENTO_INTRINSECA
    capacidade_carga: float = CAPACIDADE_CARGA_SANGUE
    volatilidade: float = VOLATILIDADE_MEDIA
    tempo_final: float = 48.0  # Horas (2 dias)
    passo_tempo: float = 0.01  # Δt pequeno para precisão
    num_trajetorias: int = 100
    semente_aleatoria: Optional[int] = 42
    
    # Parâmetros derivados
    @property
    def num_passos(self) -> int:
        return int(self.tempo_final / self.passo_tempo)
    
    @property
    def vetor_tempo(self) -> np.ndarray:
        return np.linspace(0, self.tempo_final, self.num_passos + 1)


@dataclass
class ParametrosResposaImune:
    """
    Parâmetros para o modelo estendido com resposta imune.
    """
    taxa_fagocitose: float = TAXA_FAGOCITOSE_NEUTROFILO
    populacao_imune_inicial: float = CONTAGEM_NEUTROFILOS_NORMAL * VOLUME_SANGUINEO_L
    taxa_recrutamento: float = 0.1  # Taxa de recrutamento de neutrófilos
    taxa_morte_imune: float = 0.05  # Taxa de morte natural de neutrófilos


def criar_parametros_padrao() -> ParametrosSimulacao:
    """Retorna parâmetros padrão para simulação."""
    return ParametrosSimulacao()


def criar_parametros_infeccao_severa() -> ParametrosSimulacao:
    """Retorna parâmetros para simulação de infecção severa."""
    return ParametrosSimulacao(
        populacao_inicial=1e6,
        volatilidade=VOLATILIDADE_ALTA,
        capacidade_carga=1e11,
        tempo_final=72.0
    )


def imprimir_parametros(params: ParametrosSimulacao) -> None:
    """Imprime os parâmetros de simulação de forma formatada."""
    print("=" * 60)
    print("PARÂMETROS DA SIMULAÇÃO")
    print("=" * 60)
    print(f"  População Inicial (N₀):     {params.populacao_inicial:.2e} UFC")
    print(f"  Taxa de Crescimento (r):    {params.taxa_crescimento:.4f} h⁻¹")
    print(f"  Capacidade de Carga (K):    {params.capacidade_carga:.2e} UFC")
    print(f"  Volatilidade (σ):           {params.volatilidade:.2f}")
    print(f"  Tempo Final (T):            {params.tempo_final:.1f} horas")
    print(f"  Passo de Tempo (Δt):        {params.passo_tempo:.4f} horas")
    print(f"  Número de Passos:           {params.num_passos}")
    print(f"  Número de Trajetórias:      {params.num_trajetorias}")
    print("=" * 60)
