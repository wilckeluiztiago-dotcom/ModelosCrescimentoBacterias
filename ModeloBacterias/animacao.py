#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Animação do Crescimento Bacteriano em Células Humanas
Autor: Luiz Tiago Wilcke

Gera uma animação visual do crescimento de Staphylococcus aureus
dentro de células/tecido humano, baseada na simulação SDE.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.collections import CircleCollection
import matplotlib.colors as mcolors
from typing import Tuple, List, Optional
import os

from parametros import ParametrosSimulacao, criar_parametros_padrao
from modelo_ede import ModeloEDE, MetodoSolver


class AnimadorCrescimentoBacteriano:
    """
    Classe para gerar animações do crescimento bacteriano.
    
    Visualiza bactérias (pontos dourados) crescendo e se dividindo
    dentro de um ambiente que representa células humanas.
    """
    
    def __init__(
        self,
        parametros: ParametrosSimulacao,
        largura_ambiente: float = 10.0,
        altura_ambiente: float = 8.0,
        max_bacterias_visiveis: int = 500,
        fps: int = 30,
        duracao_segundos: int = 15
    ):
        """
        Inicializa o animador.
        
        Args:
            parametros: Parâmetros da simulação SDE
            largura_ambiente: Largura da área de visualização
            altura_ambiente: Altura da área de visualização
            max_bacterias_visiveis: Máximo de bactérias a desenhar
            fps: Frames por segundo da animação
            duracao_segundos: Duração total da animação
        """
        self.params = parametros
        self.largura = largura_ambiente
        self.altura = altura_ambiente
        self.max_bacterias = max_bacterias_visiveis
        self.fps = fps
        self.duracao = duracao_segundos
        
        # Executar simulação para obter dados
        self._executar_simulacao()
        
        # Configurar posições das "células humanas" de fundo
        self._configurar_celulas_fundo()
    
    def _executar_simulacao(self) -> None:
        """Executa a simulação SDE para obter a curva de população."""
        modelo = ModeloEDE(self.params)
        self.tempo, self.populacao = modelo.simular_trajetoria_unica()
        
        # Subamostrar para animação
        num_frames = self.fps * self.duracao
        indices = np.linspace(0, len(self.tempo) - 1, num_frames, dtype=int)
        self.tempo_animacao = self.tempo[indices]
        self.populacao_animacao = self.populacao[indices]
    
    def _configurar_celulas_fundo(self) -> None:
        """Configura as posições das células humanas de fundo."""
        # Grade de células (círculos translúcidos)
        self.celulas = []
        raio_celula = 1.2
        espacamento = 2.5
        
        for x in np.arange(raio_celula, self.largura, espacamento):
            for y in np.arange(raio_celula, self.altura, espacamento):
                # Adicionar pequena variação aleatória na posição
                jitter_x = np.random.uniform(-0.2, 0.2)
                jitter_y = np.random.uniform(-0.2, 0.2)
                self.celulas.append({
                    'centro': (x + jitter_x, y + jitter_y),
                    'raio': raio_celula * np.random.uniform(0.9, 1.1)
                })
    
    def _gerar_posicoes_bacterias(self, num_bacterias: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Gera posições aleatórias para as bactérias dentro das células.
        
        Args:
            num_bacterias: Número de bactérias a posicionar
        
        Returns:
            Tupla (coordenadas_x, coordenadas_y)
        """
        x = np.random.uniform(0.5, self.largura - 0.5, num_bacterias)
        y = np.random.uniform(0.5, self.altura - 0.5, num_bacterias)
        return x, y
    
    def criar_animacao(self, salvar_arquivo: str = "crescimento_bacteriano.gif") -> None:
        """
        Cria e salva a animação.
        
        Args:
            salvar_arquivo: Nome do arquivo de saída (GIF ou MP4)
        """
        print(f"Criando animação com {len(self.tempo_animacao)} frames...")
        
        # Configurar figura com dois painéis
        fig, (ax_visual, ax_grafico) = plt.subplots(1, 2, figsize=(14, 6))
        fig.patch.set_facecolor('#1a1a2e')
        
        # === Painel Esquerdo: Visualização das bactérias ===
        ax_visual.set_xlim(0, self.largura)
        ax_visual.set_ylim(0, self.altura)
        ax_visual.set_aspect('equal')
        ax_visual.set_facecolor('#16213e')
        ax_visual.set_title("Visualização do Crescimento Bacteriano", 
                           color='white', fontsize=12, fontweight='bold')
        ax_visual.tick_params(colors='white')
        
        # Desenhar células humanas de fundo (permanentes)
        for celula in self.celulas:
            circulo = Circle(
                celula['centro'], 
                celula['raio'],
                facecolor='#e94560',  # Vermelho claro (citoplasma)
                edgecolor='#950740',  # Vermelho escuro (membrana)
                alpha=0.3,
                linewidth=2
            )
            ax_visual.add_patch(circulo)
            
            # Núcleo da célula
            nucleo = Circle(
                celula['centro'],
                celula['raio'] * 0.3,
                facecolor='#0f3460',
                alpha=0.5
            )
            ax_visual.add_patch(nucleo)
        
        # Scatter plot para bactérias (vazio inicialmente)
        bacterias_scatter = ax_visual.scatter([], [], s=15, c='gold', alpha=0.8,
                                              edgecolors='darkorange', linewidths=0.5)
        
        # Texto de informação
        texto_tempo = ax_visual.text(
            0.02, 0.98, '', transform=ax_visual.transAxes,
            fontsize=10, color='white', verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.7)
        )
        
        # === Painel Direito: Gráfico temporal ===
        ax_grafico.set_facecolor('#16213e')
        ax_grafico.set_xlim(0, self.params.tempo_final)
        ax_grafico.set_ylim(self.params.populacao_inicial * 0.5, 
                           self.params.capacidade_carga * 1.2)
        ax_grafico.set_yscale('log')
        ax_grafico.set_xlabel("Tempo (horas)", color='white', fontsize=10)
        ax_grafico.set_ylabel("População (UFC)", color='white', fontsize=10)
        ax_grafico.set_title("Curva de Crescimento", color='white', 
                            fontsize=12, fontweight='bold')
        ax_grafico.tick_params(colors='white')
        ax_grafico.grid(True, alpha=0.2, color='white')
        
        # Linha horizontal para capacidade de carga
        ax_grafico.axhline(self.params.capacidade_carga, color='red', 
                          linestyle='--', alpha=0.5, label='Capacidade de Carga (K)')
        
        # Linha do gráfico (vazia inicialmente)
        linha_populacao, = ax_grafico.plot([], [], 'gold', linewidth=2, 
                                           label='População Bacteriana')
        ax_grafico.legend(loc='lower right', facecolor='#16213e', 
                         labelcolor='white', framealpha=0.8)
        
        # Barra de progresso
        progresso_bg = FancyBboxPatch(
            (0.1, -0.12), 0.8, 0.05, 
            transform=ax_grafico.transAxes,
            boxstyle="round,pad=0.01",
            facecolor='#333333',
            edgecolor='white',
            clip_on=False
        )
        ax_grafico.add_patch(progresso_bg)
        
        progresso_fill = FancyBboxPatch(
            (0.1, -0.12), 0.0, 0.05,
            transform=ax_grafico.transAxes,
            boxstyle="round,pad=0.01",
            facecolor='#e94560',
            edgecolor='none',
            clip_on=False
        )
        ax_grafico.add_patch(progresso_fill)
        
        plt.tight_layout()
        
        # Armazenar posições das bactérias para movimento suave
        self.posicoes_x = np.random.uniform(0.5, self.largura - 0.5, self.max_bacterias)
        self.posicoes_y = np.random.uniform(0.5, self.altura - 0.5, self.max_bacterias)
        
        def atualizar_frame(frame: int):
            """Função de atualização para cada frame da animação."""
            tempo_atual = self.tempo_animacao[frame]
            populacao_atual = self.populacao_animacao[frame]
            
            # Número de bactérias visíveis (escalonado logaritmicamente)
            if populacao_atual > 0:
                # Mapear população para número visual
                fator_escala = np.log10(populacao_atual + 1) / np.log10(self.params.capacidade_carga)
                num_visiveis = int(min(self.max_bacterias * fator_escala, self.max_bacterias))
                num_visiveis = max(1, num_visiveis)
            else:
                num_visiveis = 0
            
            # Atualizar posições das bactérias (movimento browniano visual)
            self.posicoes_x += np.random.normal(0, 0.05, self.max_bacterias)
            self.posicoes_y += np.random.normal(0, 0.05, self.max_bacterias)
            
            # Manter dentro dos limites
            self.posicoes_x = np.clip(self.posicoes_x, 0.3, self.largura - 0.3)
            self.posicoes_y = np.clip(self.posicoes_y, 0.3, self.altura - 0.3)
            
            # Atualizar scatter
            bacterias_scatter.set_offsets(
                np.column_stack([self.posicoes_x[:num_visiveis], 
                                self.posicoes_y[:num_visiveis]])
            )
            
            # Cor baseada na densidade (amarelo -> laranja -> vermelho)
            if populacao_atual > 0:
                intensidade = min(1.0, np.log10(populacao_atual) / np.log10(self.params.capacidade_carga))
                cor = plt.cm.YlOrRd(intensidade)
                bacterias_scatter.set_facecolor(cor)
            
            # Atualizar texto
            texto_tempo.set_text(
                f"Tempo: {tempo_atual:.1f} h\n"
                f"População: {populacao_atual:.2e} UFC"
            )
            
            # Atualizar gráfico
            linha_populacao.set_data(
                self.tempo_animacao[:frame+1],
                self.populacao_animacao[:frame+1]
            )
            
            # Atualizar barra de progresso
            progresso = frame / (len(self.tempo_animacao) - 1)
            progresso_fill.set_width(0.8 * progresso)
            
            return bacterias_scatter, texto_tempo, linha_populacao, progresso_fill
        
        # Criar animação
        anim = FuncAnimation(
            fig, atualizar_frame,
            frames=len(self.tempo_animacao),
            interval=1000 // self.fps,
            blit=False
        )
        
        # Salvar animação
        print(f"Salvando animação em: {salvar_arquivo}")
        if salvar_arquivo.endswith('.gif'):
            writer = PillowWriter(fps=self.fps)
            anim.save(salvar_arquivo, writer=writer)
        else:
            anim.save(salvar_arquivo, fps=self.fps, dpi=100)
        
        print(f"Animação salva com sucesso!")
        plt.close()


def criar_animacao_simples(
    parametros: Optional[ParametrosSimulacao] = None,
    arquivo_saida: str = "crescimento_bacteriano.gif"
) -> None:
    """
    Função de conveniência para criar uma animação rápida.
    
    Args:
        parametros: Parâmetros da simulação (usa padrão se None)
        arquivo_saida: Nome do arquivo de saída
    """
    if parametros is None:
        parametros = criar_parametros_padrao()
        parametros.tempo_final = 24.0  # Reduzir para animação mais curta
    
    animador = AnimadorCrescimentoBacteriano(
        parametros,
        fps=20,
        duracao_segundos=10
    )
    animador.criar_animacao(arquivo_saida)


# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("ANIMAÇÃO DE CRESCIMENTO BACTERIANO ESTOCÁSTICO")
    print("Staphylococcus aureus em Tecido Humano")
    print("=" * 60)
    
    # Criar parâmetros personalizados para animação
    params = criar_parametros_padrao()
    params.tempo_final = 36.0  # 36 horas
    params.volatilidade = 0.25  # Volatilidade visível
    
    # Criar animação
    criar_animacao_simples(params, "crescimento_bacteriano.gif")
