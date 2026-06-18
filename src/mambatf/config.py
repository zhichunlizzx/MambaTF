from pathlib import Path


TARGET_LIST = [
    'ARNT','ASH1L','ATF1','ATF7','BHLHE40','CREB1',
    'CREM','CUX1','E2F8','E4F1','ELF1', 'ELF4',
    'ESRRA','ETS1','ETV6','FOSL1', 'FOXA1','FOXK2',
    'FOXM1','GATAD2B','HES1','IKZF1', 'JUN','JUNB',
    'JUND','LEF1','MAX', 'MAZ','MBD2','MEF2A',
    'MNT','MXI1','MYBL2', 'MYC','NEUROD1','NFATC3',
    'NFIC','NFXL1','NKRF', 'NR2C1','NR2F1','NR2F2',
    'NR2F6','NRF1', 'POU5F1','RFX5','RUNX1','SETDB1',
    'SIX5', 'SKIL','SMAD1','SMAD5','SOX6','SP1',
    'SREBF1', 'STAT5A','TBP','TCF7','TCF7L2','TCF12',
    'TEAD4', 'USF2','ZBED1','ZBTB7A','ZBTB11','ZBTB40',
    'ZNF24','ZNF274','ZNF282','ZNF407','ZNF592','ZSCAN29',
    'ZZZ3', 'ATF3','BACH1','CEBPB','CEBPZ', 'CTCF',
    'MAFF','REST','ZBTB33', 'RFX1', 'SPI1', 'ZKSCAN1',
    'PKNOX1', 'ATF2', 'EGR1', 'MAFK', 'ZNF384', 'ELK1'
]


SEQ_SOURCES = [
    {
        "seq_id": 0,
        "cell_type": "K562",
        "atac_bw": "/local1/zzx/hg19_data/atac-seq/01norm/k562_ENCFF092ESJ_minmax01.bw",
        "peak_bed": "/local1/zzx/hg19_data/atac-seq/peak/hg19_bed3/ENCFF092ESJ.bed",
    },
    {
        "seq_id": 1,
        "cell_type": "K562",
        "atac_bw": "/local1/zzx/hg19_data/atac-seq/01norm/k562_ENCFF093IIW_minmax01.bw",
        "peak_bed": "/local1/zzx/hg19_data/atac-seq/peak/hg19_bed3/ENCFF093IIW.bed",
    },
    {
        "seq_id": 2,
        "cell_type": "K562",
        "atac_bw": "/local1/zzx/hg19_data/atac-seq/01norm/k562_ENCFF156WZT_minmax01.bw",
        "peak_bed": "/local1/zzx/hg19_data/atac-seq/peak/hg19_bed3/ENCFF156WZT.bed",
    },
    {
        "seq_id": 3,
        "cell_type": "K562",
        "atac_bw": "/local1/zzx/hg19_data/atac-seq/01norm/k562_ENCFF451IKJ_minmax01.bw",
        "peak_bed": "/local1/zzx/hg19_data/atac-seq/peak/hg19_bed3/ENCFF451IKJ.bed",
    },
    {
        "seq_id": 4,
        "cell_type": "GM12878",
        "atac_bw": "/local1/zzx/hg19_data/atac-seq/01norm/gm_ENCFF316PVI_minmax01.bw",
        "peak_bed": "/local1/zzx/hg19_data/atac-seq/peak/hg19_bed3/gm_ENCFF470YYO.hg19.bed",
    },
    {
        "seq_id": 5,
        "cell_type": "MCF7",
        "atac_bw": "/local1/zzx/hg19_data/atac-seq/01norm/mcf7.hg19.ENCFF782BVX_minmax01.bw",
        "peak_bed": "/local1/zzx/hg19_data/atac-seq/peak/hg19_bed3/mcf_ENCFF821OEF.hg19.bed",
    },
    {
        "seq_id": 6,
        "cell_type": "K562",
        "atac_bw": "/local1/zzx/hg19_data/atac-seq/01norm/K562_ENCFF357GNC_minmax01.bw",
        "peak_bed": "/local1/zzx/hg19_data/atac-seq/new_bw/hg19/K562_ENCFF333TAT.bed",
    },
    {
        "seq_id": 7,
        "cell_type": "K562",
        "atac_bw": "/local1/zzx/hg19_data/atac-seq/01norm/K562_ENCFF600FDO_minmax01.bw",
        "peak_bed": "/local1/zzx/hg19_data/atac-seq/new_bw/hg19/K562_ENCFF558BLC.bed",
    },
    {
        "seq_id": 8,
        "cell_type": "GM12878",
        "atac_bw": "/local1/zzx/hg19_data/atac-seq/01norm/GM12878_ENCFF180ZAY_minmax01.bw",
        "peak_bed": "/local1/zzx/hg19_data/atac-seq/new_bw/hg19/GM12878_ENCFF470YYO.bed",
    },
    {
        "seq_id": 9,
        "cell_type": "MCF7",
        "atac_bw": "/local1/zzx/hg19_data/atac-seq/01norm/MCF-7_ENCFF976UNK_minmax01.bw",
        "peak_bed": "/local1/zzx/hg19_data/atac-seq/new_bw/hg19/MCF-7_ENCFF821OEF.bed",
    },
]


LABEL_ROOTS = {
    "K562": Path("/local5/zzx/KAS_TFBS_label/K562/macs2_narrow_peak"),
    "GM12878": Path("/local5/zzx/KAS_TFBS_label/GM12878/macs2_narrow_peak"),
    "MCF7": Path("/local5/zzx/KAS_TFBS_label/MCF7/macs2_narrow_peak"),
}


SPECIAL_LABEL_DIR_NAMES = {
    ("MCF7", "MNT"): "MNT11",
}


DISABLED_LABELS = {
    ("MCF7", "MNT"),
}


def resolve_label_file(cell_type: str, tf: str):
    if (cell_type, tf) in DISABLED_LABELS:
        return None
    root = LABEL_ROOTS[cell_type]
    dir_name = SPECIAL_LABEL_DIR_NAMES.get((cell_type, tf), tf)
    label_path = root / dir_name / f"{tf}.bw"
    return str(label_path) if label_path.exists() else None


def build_label_manifest():
    manifest = {}
    for source in SEQ_SOURCES:
        seq_id = source["seq_id"]
        cell_type = source["cell_type"]
        label_files = []
        label_mask = []
        for tf in TARGET_LIST:
            label_file = resolve_label_file(cell_type, tf)
            label_files.append(label_file)
            label_mask.append(1.0 if label_file is not None else 0.0)
        manifest[seq_id] = {
            "cell_type": cell_type,
            "label_files": label_files,
            "label_mask": label_mask,
        }
    return manifest


LABEL_MANIFEST = build_label_manifest()


def build_sequence_data_file():
    return [[ [source["atac_bw"]] for source in SEQ_SOURCES ]]
