import numpy as np
import torch
from typing import Tuple, Dict, List
from sklearn.metrics import confusion_matrix

def evaluate_superpixel_decisions(superpixel_labels: np.ndarray,
                                  weed_probs: np.ndarray,
                                  ground_truth: np.ndarray,
                                  weed_id: int,
                                  threshold: float = 0.10) -> Dict[str, float]:
    """
    Calcola le metriche decisionali (AQ, Over-spraying, Under-spraying) 
    basandosi sulle REALI macro-decisioni a livello di superpixel.
    
    Args:
        threshold: La soglia dell'agricoltore (tau). Se la probabilità media 
                   del superpixel >= threshold, viene TRATTATO (Spruzzato).

    Ritorna sia i tassi sia i CONTEGGI GREZZI (fp_px, fn_px, weed_px, clean_px).
    I conteggi servono per aggregare piu' immagini con media MICRO (pooling di
    numeratori e denominatori); mediare i tassi per-immagine (macro) e' scorretto
    perche' ogni immagine ha denominatori diversi, e le immagini senza weed
    contribuiscono un under-spraying di 0.0 che non e' definito.
    """
    max_label = int(superpixel_labels.max())
    
    # Contatori globali per l'intera immagine (in numero di pixel reali)
    total_fp_pixels = 0  # Pixel sani spruzzati (Spreco)
    total_fn_pixels = 0  # Pixel infestati non spruzzati (Danno raccolto)
    
    total_clean_pixels_in_gt = (ground_truth != weed_id).sum()
    total_weed_pixels_in_gt = (ground_truth == weed_id).sum()
    
    aq_total = 0.0
    
    for label in range(1, max_label + 1):
        mask = superpixel_labels == label
        if not mask.any():
            continue
        
        # 1. LA REALTÀ (Ground Truth) del Superpixel
        # Quanti pixel di erbaccia reale ci sono in questo blocco?
        true_weed_count = (ground_truth[mask] == weed_id).sum()
        superpixel_area = mask.sum()

        # 2. LA DECISIONE DEL SISTEMA (Informata dal Modello)
        # Qual è la probabilità media stimata dal modello?
        mean_prob = float(weed_probs[mask].mean())
        
        # L'agricoltore decide di spruzzare questo superpixel?
        is_treated = mean_prob >= threshold
        
        # 3. CALCOLO DELLE METRICHE (Pixel Impact)
        if is_treated:
            # Se lo spruzziamo, contiamo i pixel che NON dovevano essere spruzzati (FP)
            # Ovvero tutti i pixel sani all'interno di questo superpixel
            total_fp_pixels += (superpixel_area - true_weed_count)
            
            # AQ: quanti pixel stiamo coprendo in questo superpixel
            aq_total += abs(superpixel_area - true_weed_count)
        else:
            # Se NON lo spruzziamo, contiamo i pixel infestati che abbiamo mancato (FN)
            total_fn_pixels += true_weed_count
            
            # AQ: abbiamo mancato la weed reale
            aq_total += true_weed_count

    # 4. Tassi finali (Over e Under spraying)
    over_spray_rate = total_fp_pixels / total_clean_pixels_in_gt if total_clean_pixels_in_gt > 0 else 0.0
    under_spray_rate = total_fn_pixels / total_weed_pixels_in_gt if total_weed_pixels_in_gt > 0 else 0.0
    
    return {
        "aq_spatial_absolute": float(aq_total),
        "overspreading_rate": float(over_spray_rate),
        "underspreading_rate": float(under_spray_rate),
        # conteggi grezzi per il pooling micro-averaged
        "fp_px": int(total_fp_pixels),
        "fn_px": int(total_fn_pixels),
        "clean_px": int(total_clean_pixels_in_gt),
        "weed_px": int(total_weed_pixels_in_gt),
    }

def expected_calibration_error_superpixel(superpixel_labels: np.ndarray,
                                          weed_probs: np.ndarray,
                                          ground_truth: np.ndarray,
                                          weed_id: int,
                                          n_bins: int = 10,
                                          binning: str = "quantile") -> Tuple[float, List[float], List[float]]:
    """
    Calcola ECE a livello di superpixel: confidence = probabilita' media di weed
    della regione, target = frazione reale di weed nella regione.

    ATTENZIONE: questa metrica va calcolata sui superpixel SLIC ORIGINALI, non su
    quelli uniti da merge_adjacent_superpixels. Il merge unisce tutti i vicini con
    lo stesso stato treat/no-treat, cioe' produce le componenti connesse di una
    maschera binaria: ~200 superpixel collassano in 1-3 regioni, e l'ECE finisce
    per essere calcolato su una manciata di punti (su 1 solo punto quando l'intera
    immagine ha stato uniforme). Rende inoltre l'ECE dipendente da tau, che invece
    non deve influenzarlo.

    Args:
        superpixel_labels: mappa di label dei superpixel [H, W] (NON uniti)
        weed_probs: probabilità weed da modello [H, W]
        ground_truth: ground truth dei pixel [H, W]
        weed_id: indice della classe weed
        n_bins: numero di bin di confidenza
        binning: "quantile" (equal-mass, default) oppure "uniform" (equal-width).
            Con prevalenza di weed di pochi punti percentuali i bin equal-width
            sono degeneri: ~95% dei superpixel cade nel primo bin, che da solo
            determina l'ECE, mentre i bin alti - dove la decisione di trattare
            viene effettivamente presa - pesano quasi zero. I bin equal-mass danno
            a ogni bin lo stesso peso e rendono il numero confrontabile fra
            modelli e fra dataset con prevalenza diversa.

    Returns:
        ece, accuracy_per_bin, confidence_per_bin
    """
    max_label = int(superpixel_labels.max())
    superpixel_mean_probs = []
    superpixel_true_weed = []
    
    for label in range(1, max_label + 1):
        mask = superpixel_labels == label
        if not mask.any():
            continue
        
        mean_prob = float(weed_probs[mask].mean())
        true_weed_ratio = float((ground_truth[mask] == weed_id).sum() / mask.sum())
        
        superpixel_mean_probs.append(mean_prob)
        superpixel_true_weed.append(true_weed_ratio)
    
    superpixel_mean_probs = np.array(superpixel_mean_probs)
    superpixel_true_weed = np.array(superpixel_true_weed)
    
    if len(superpixel_mean_probs) == 0:
        return 0.0, [], []

    if binning == "quantile":
        # bin equal-mass: bordi ai quantili dei dati, deduplicati (le probabilita'
        # possono essere molto concentrate e produrre bordi coincidenti).
        bin_boundaries = np.unique(
            np.quantile(superpixel_mean_probs, np.linspace(0.0, 1.0, n_bins + 1))
        )
    elif binning == "uniform":
        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError(f"binning sconosciuto: {binning!r} (usa 'quantile' o 'uniform')")

    n_effective = len(bin_boundaries) - 1
    ece = 0.0
    accuracy_per_bin = []
    confidence_per_bin = []

    for i in range(n_effective):
        lower = bin_boundaries[i]
        upper = bin_boundaries[i + 1]

        in_bin = (superpixel_mean_probs >= lower) & (superpixel_mean_probs < upper)
        if i == n_effective - 1:
            in_bin = (superpixel_mean_probs >= lower) & (superpixel_mean_probs <= upper)

        if in_bin.sum() == 0:
            # bin vuoto: peso zero, non contribuisce. Non lo riportiamo affatto,
            # invece di appendere 0.0 che sporca il reliability diagram.
            continue

        accuracy = float(superpixel_true_weed[in_bin].mean())
        confidence = float(superpixel_mean_probs[in_bin].mean())

        accuracy_per_bin.append(accuracy)
        confidence_per_bin.append(confidence)

        weight = float(in_bin.sum() / len(superpixel_mean_probs))
        ece += weight * abs(accuracy - confidence)

    return ece, accuracy_per_bin, confidence_per_bin


def approximation_quality_spatial_absolute(superpixel_labels: np.ndarray,
                                           weed_preds: np.ndarray,
                                           ground_truth: np.ndarray,
                                           weed_id: int) -> float:
    """
    Calcola AQ spaziale assoluta (somma errori assoluti per superpixel).
    
    AQ = sum(|P_s - G_s|) dove:
    - P_s = pixel weed predetti nel superpixel s
    - G_s = pixel weed reali nel superpixel s
    
    Returns:
        AQ value (pixel count difference)
    """
    max_label = int(superpixel_labels.max())
    aq_total = 0.0
    
    for label in range(1, max_label + 1):
        mask = superpixel_labels == label
        if not mask.any():
            continue
        
        pred_weed_count = float((weed_preds[mask] == weed_id).sum())
        true_weed_count = float((ground_truth[mask] == weed_id).sum())
        
        aq_total += abs(pred_weed_count - true_weed_count)
    
    return aq_total


def overspreading_rate(superpixel_labels: np.ndarray,
                       weed_preds: np.ndarray,
                       ground_truth: np.ndarray,
                       weed_id: int) -> float:
    """
    Over-spraying Rate: frazione di area non infestata trattata come weed.
    
    Over-spraying = Area(FP) / Area(¬weed in GT)
    
    Misura spreco economico e danno ambientale.
    """
    non_weed_gt = ground_truth != weed_id
    false_positives = (weed_preds == weed_id) & non_weed_gt
    
    if non_weed_gt.sum() == 0:
        return 0.0
    
    return float(false_positives.sum() / non_weed_gt.sum())


def underspreading_rate(superpixel_labels: np.ndarray,
                        weed_preds: np.ndarray,
                        ground_truth: np.ndarray,
                        weed_id: int) -> float:
    """
    Under-spraying Rate: frazione di area infestata non trattata.
    
    Under-spraying = Area(FN) / Area(weed in GT)
    
    Misura danno biologico alla resa del raccolto.
    """
    weed_gt = ground_truth == weed_id
    false_negatives = (weed_preds != weed_id) & weed_gt
    
    if weed_gt.sum() == 0:
        return 0.0
    
    return float(false_negatives.sum() / weed_gt.sum())


def compute_all_calibration_metrics(superpixel_labels: np.ndarray,
                                    weed_probs: np.ndarray,
                                    weed_preds: np.ndarray,
                                    ground_truth: np.ndarray,
                                    weed_id: int,
                                    n_bins: int = 10) -> Dict:
    """
    Calcola tutte le metriche di calibrazione e qualità spaziale.
    """
    ece, acc_per_bin, conf_per_bin = expected_calibration_error_superpixel(
        superpixel_labels, weed_probs, ground_truth, weed_id, n_bins
    )
    
    aq = approximation_quality_spatial_absolute(
        superpixel_labels, weed_preds, ground_truth, weed_id
    )
    
    over_spray = overspreading_rate(
        superpixel_labels, weed_preds, ground_truth, weed_id
    )
    
    under_spray = underspreading_rate(
        superpixel_labels, weed_preds, ground_truth, weed_id
    )
    
    return {
        "ece": ece,
        "accuracy_per_bin": acc_per_bin,
        "confidence_per_bin": conf_per_bin,
        "aq_spatial_absolute": aq,
        "overspreading_rate": over_spray,
        "underspreading_rate": under_spray,
    }
