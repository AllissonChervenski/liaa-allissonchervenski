#!/usr/bin/env bash
# ==============================================================================
# Script de automação de download do dataset NinaPro DB3
#
# Fonte: https://ninapro.hevs.ch/files/db3_Preproc/sx_0.zip (x = 1 .. 11)
# Destino padrão: data/raw/ninapro_db3/
# ==============================================================================

set -euo pipefail

BASE_URL="https://ninapro.hevs.ch/files/db3_Preproc"
OUTPUT_DIR="${1:-data/raw/ninapro_db3}"
START_SUBJECT="${START_SUBJECT:-1}"
END_SUBJECT="${END_SUBJECT:-11}"

mkdir -p "$OUTPUT_DIR"

echo "=========================================================="
echo "Iniciando download do dataset NinaPro DB3 (Sujeitos $START_SUBJECT a $END_SUBJECT)"
echo "Destino: $OUTPUT_DIR"
echo "=========================================================="

FAILED=()

for s in $(seq "$START_SUBJECT" "$END_SUBJECT"); do
    FILENAME="s${s}_0.zip"
    URL="${BASE_URL}/${FILENAME}"
    DEST="${OUTPUT_DIR}/${FILENAME}"

    echo ""
    echo "----------------------------------------------------------"
    echo "[Sujeito $s/11] Verificando $FILENAME..."

    # Se o arquivo já existe e o zip está íntegro, pular
    if [ -f "$DEST" ]; then
        if unzip -t -q "$DEST" 2>/dev/null; then
            SIZE=$(stat -c%s "$DEST" 2>/dev/null || stat -f%z "$DEST" 2>/dev/null || du -b "$DEST" | cut -f1)
            FORMATTED_SIZE=$(numfmt --to=iec-i --suffix=B "$SIZE" 2>/dev/null || echo "$SIZE bytes")
            echo "-> $FILENAME já existe e é válido ($FORMATTED_SIZE). Pulando."
            continue
        else
            echo "-> $FILENAME existe mas parece incompleto ou corrompido. Tentando retomar download com curl -C -..."
        fi
    fi

    echo "-> Baixando $URL -> $DEST ..."
    if curl --fail \
            --location \
            --continue-at - \
            --retry 5 \
            --retry-delay 3 \
            --progress-bar \
            -o "$DEST" \
            "$URL"; then

        # Validação de integridade do arquivo zip
        if unzip -t -q "$DEST" 2>/dev/null; then
            SIZE=$(stat -c%s "$DEST" 2>/dev/null || stat -f%z "$DEST" 2>/dev/null || du -b "$DEST" | cut -f1)
            FORMATTED_SIZE=$(numfmt --to=iec-i --suffix=B "$SIZE" 2>/dev/null || echo "$SIZE bytes")
            echo "-> Sucesso: $FILENAME baixado e verificado com integridade ($FORMATTED_SIZE)."
        else
            echo "-> AVISO: $FILENAME foi baixado, mas teste de integridade unzip falhou."
            FAILED+=("$FILENAME (zip corrompido)")
        fi
    else
        echo "-> ERRO ao baixar $URL"
        FAILED+=("$FILENAME (falha no download curl)")
    fi
done

echo ""
echo "=========================================================="
echo "Relatório Final de Download - NinaPro DB3"
echo "=========================================================="
echo "Diretório: $OUTPUT_DIR"
ls -lh "$OUTPUT_DIR"

if [ ${#FAILED[@]} -eq 0 ]; then
    echo ""
    echo "Todos os arquivos foram baixados e verificados com integridade com sucesso!"
    exit 0
else
    echo ""
    echo "Erros encontrados nos seguintes arquivos:"
    for f in "${FAILED[@]}"; do
        echo " - $f"
    done
    exit 1
fi
