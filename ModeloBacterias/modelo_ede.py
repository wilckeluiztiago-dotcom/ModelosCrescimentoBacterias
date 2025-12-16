#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modelo de Equações Diferenciais Estocásticas para Crescimento Bacteriano
Autor: Luiz Tiago Wilcke

Implementa solvers numéricos (Euler-Maruyama, Milstein) para a EDE logística:
    dN = r*N*(1 - N/K) dt + σ*N dW

Este módulo é o núcleo matemático do simulador.
"""

import numpy as np
from typing import Tuple, Callable, Optional
from dataclasses import dataclass
from enum import Enum

from parametros import ParametrosSimulacao


class MetodoSolver(Enum):
    """Enumeração dos métodos numéricos disponíveis."""
    EULER_MARUYAMA = "euler_maruyama"
    MILSTEIN = "milstein"


@dataclass
class ResultadoSimulacao:
    """
    Armazena os resultados de uma simulação.
    
    Atributos:
        tempo: Vetor de tempos
        populacao: Matriz de populações [trajetória, tempo]
        media: Média das trajetórias
        desvio_padrao: Desvio padrão das trajetórias
        percentil_5: Percentil 5% (banda inferior)
        percentil_95: Percentil 95% (banda superior)
    """
    tempo: np.ndarray
    populacao: np.ndarray
    media: np.ndarray
    desvio_padrao: np.ndarray
    percentil_5: np.ndarray
    percentil_95: np.ndarray


class ModeloEDE:
    """
    Classe principal para simulação de EDEs de crescimento bacteriano.
    
    Implementa a EDE logística estocástica:
        dN_t = μ(N_t) dt + σ(N_t) dW_t
    
    Onde:
        μ(N) = r * N * (1 - N/K)  [Deriva - Drift]
        σ(N) = σ * N              [Difusão - Ruído multiplicativo]
    """
    
    def __init__(self, parametros: ParametrosSimulacao):
        """
        Inicializa o modelo com os parâmetros fornecidos.
        
        Args:
            parametros: Objeto ParametrosSimulacao com configurações
        """
        self.params = parametros
        self._configurar_gerador_aleatorio()
    
    def _configurar_gerador_aleatorio(self) -> None:
        """Configura a semente do gerador de números aleatórios."""
        if self.params.semente_aleatoria is not None:
            np.random.seed(self.params.semente_aleatoria)
    
    # =========================================================================
    # FUNÇÕES DE DERIVA E DIFUSÃO
    # =========================================================================
    
    def deriva(self, populacao: np.ndarray) -> np.ndarray:
        """
        Calcula o termo de deriva (drift) da EDE.
        
        μ(N) = r * N * (1 - N/K)
        
        Args:
            populacao: População atual (pode ser vetor para múltiplas trajetórias)
        
        Returns:
            Valor da deriva
        """
        r = self.params.taxa_crescimento
        K = self.params.capacidade_carga
        return r * populacao * (1.0 - populacao / K)
    
    def difusao(self, populacao: np.ndarray) -> np.ndarray:
        """
        Calcula o termo de difusão da EDE.
        
        σ(N) = σ * N  (ruído multiplicativo)
        
        Args:
            populacao: População atual
        
        Returns:
            Valor da difusão
        """
        sigma = self.params.volatilidade
        return sigma * populacao
    
    def derivada_difusao(self, populacao: np.ndarray) -> np.ndarray:
        """
        Calcula a derivada do termo de difusão (para Milstein).
        
        dσ/dN = σ
        
        Args:
            populacao: População atual
        
        Returns:
            Derivada da difusão (constante = σ)
        """
        return np.full_like(populacao, self.params.volatilidade)
    
    # =========================================================================
    # MÉTODOS NUMÉRICOS
    # =========================================================================
    
    def passo_euler_maruyama(
        self, 
        populacao_atual: np.ndarray, 
        dt: float, 
        dW: np.ndarray
    ) -> np.ndarray:
        """
        Executa um passo do método de Euler-Maruyama.
        
        Y_{n+1} = Y_n + μ(Y_n) Δt + σ(Y_n) ΔW_n
        
        Args:
            populacao_atual: População no tempo atual
            dt: Passo de tempo Δt
            dW: Incremento browniano ΔW ~ N(0, Δt)
        
        Returns:
            População no próximo passo de tempo
        """
        mu = self.deriva(populacao_atual)
        sigma = self.difusao(populacao_atual)
        
        populacao_proxima = populacao_atual + mu * dt + sigma * dW
        
        # Garantir que a população não seja negativa
        return np.maximum(populacao_proxima, 0.0)
    
    def passo_milstein(
        self, 
        populacao_atual: np.ndarray, 
        dt: float, 
        dW: np.ndarray
    ) -> np.ndarray:
        """
        Executa um passo do método de Milstein (ordem forte 1.0).
        
        Y_{n+1} = Y_n + μ(Y_n)Δt + σ(Y_n)ΔW + 0.5*σ(Y_n)*σ'(Y_n)*(ΔW² - Δt)
        
        Args:
            populacao_atual: População no tempo atual
            dt: Passo de tempo Δt
            dW: Incremento browniano ΔW
        
        Returns:
            População no próximo passo de tempo
        """
        mu = self.deriva(populacao_atual)
        sigma = self.difusao(populacao_atual)
        sigma_prime = self.derivada_difusao(populacao_atual)
        
        # Termo de correção de Milstein
        correcao_milstein = 0.5 * sigma * sigma_prime * (dW**2 - dt)
        
        populacao_proxima = populacao_atual + mu * dt + sigma * dW + correcao_milstein
        
        return np.maximum(populacao_proxima, 0.0)
    
    # =========================================================================
    # SIMULAÇÃO COMPLETA
    # =========================================================================
    
    def simular(
        self, 
        metodo: MetodoSolver = MetodoSolver.MILSTEIN
    ) -> ResultadoSimulacao:
        """
        Executa a simulação completa de Monte Carlo.
        
        Args:
            metodo: Método numérico a ser usado (Euler ou Milstein)
        
        Returns:
            ResultadoSimulacao contendo todas as trajetórias e estatísticas
        """
        dt = self.params.passo_tempo
        n_passos = self.params.num_passos
        n_trajetorias = self.params.num_trajetorias
        N0 = self.params.populacao_inicial
        
        # Matriz para armazenar todas as trajetórias
        populacao = np.zeros((n_trajetorias, n_passos + 1))
        populacao[:, 0] = N0
        
        # Selecionar função de passo baseada no método
        if metodo == MetodoSolver.EULER_MARUYAMA:
            funcao_passo = self.passo_euler_maruyama
        else:
            funcao_passo = self.passo_milstein
        
        # Gerar todos os incrementos brownianos de uma vez (eficiência)
        # dW ~ N(0, dt) = sqrt(dt) * N(0, 1)
        incrementos_brownianos = np.sqrt(dt) * np.random.randn(n_trajetorias, n_passos)
        
        # Loop temporal
        for i in range(n_passos):
            populacao[:, i + 1] = funcao_passo(
                populacao[:, i], 
                dt, 
                incrementos_brownianos[:, i]
            )
        
        # Calcular estatísticas
        tempo = self.params.vetor_tempo
        media = np.mean(populacao, axis=0)
        desvio_padrao = np.std(populacao, axis=0)
        percentil_5 = np.percentile(populacao, 5, axis=0)
        percentil_95 = np.percentile(populacao, 95, axis=0)
        
        return ResultadoSimulacao(
            tempo=tempo,
            populacao=populacao,
            media=media,
            desvio_padrao=desvio_padrao,
            percentil_5=percentil_5,
            percentil_95=percentil_95
        )
    
    def simular_trajetoria_unica(
        self, 
        metodo: MetodoSolver = MetodoSolver.MILSTEIN
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula uma única trajetória (útil para animações).
        
        Returns:
            Tupla (tempo, populacao)
        """
        dt = self.params.passo_tempo
        n_passos = self.params.num_passos
        N0 = self.params.populacao_inicial
        
        tempo = self.params.vetor_tempo
        populacao = np.zeros(n_passos + 1)
        populacao[0] = N0
        
        if metodo == MetodoSolver.EULER_MARUYAMA:
            funcao_passo = self.passo_euler_maruyama
        else:
            funcao_passo = self.passo_milstein
        
        for i in range(n_passos):
            dW = np.sqrt(dt) * np.random.randn()
            pop_atual = np.array([populacao[i]])
            populacao[i + 1] = funcao_passo(pop_atual, dt, np.array([dW]))[0]
        
        return tempo, populacao


def calcular_solucao_deterministica(
    params: ParametrosSimulacao
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula a solução analítica da equação logística determinística.
    
    N(t) = K / (1 + ((K - N0)/N0) * exp(-r*t))
    
    Útil para comparação com a solução estocástica.
    
    Args:
        params: Parâmetros da simulação
    
    Returns:
        Tupla (tempo, populacao_deterministicaistica)
    """
    tempo = params.vetor_tempo
    N0 = params.populacao_inicial
    K = params.capacidade_carga
    r = params.taxa_crescimento
    
    # Solução analítica da equação logística
    populacao = K / (1.0 + ((K - N0) / N0) * np.exp(-r * tempo))
    
    return tempo, populacao
