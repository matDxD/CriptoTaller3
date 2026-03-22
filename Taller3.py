import numpy as np

class DESAcademia:
    def __init__(self, verbose=False):
        self.verbose = verbose
        # Tablas FIPS 46 (Parametrizables)
        # Transformación IP
        self.IP = [58, 50, 42, 34, 26, 18, 10, 2, 60, 52, 44, 36, 28, 20, 12, 4,
                   62, 54, 46, 38, 30, 22, 14, 6, 64, 56, 48, 40, 32, 24, 16, 8,
                   57, 49, 41, 33, 25, 17, 9, 1, 59, 51, 43, 35, 27, 19, 11, 3,
                   61, 53, 45, 37, 29, 21, 13, 5, 63, 55, 47, 39, 31, 23, 15, 7]
        #Transformación IP-1
        self.FP = [40, 8, 48, 16, 56, 24, 64, 32, 39, 7, 47, 15, 55, 23, 63, 31,
                   38, 6, 46, 14, 54, 22, 62, 30, 37, 5, 45, 13, 53, 21, 61, 29,
                   36, 4, 44, 12, 52, 20, 60, 28, 35, 3, 43, 11, 51, 19, 59, 27,
                   34, 2, 42, 10, 50, 18, 58, 26, 33, 1, 41, 9, 49, 17, 57, 25]
        #Transformación 32 a 48
        self.E = [32, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8, 9, 8, 9, 10, 11, 12, 13,
                  12, 13, 14, 15, 16, 17, 16, 17, 18, 19, 20, 21, 20, 21, 22, 23, 24, 25,
                  24, 25, 26, 27, 28, 29, 28, 29, 30, 31, 32, 1]
        #Transformación final de la función F
        self.P_TABLE = [16, 7, 20, 21, 29, 12, 28, 17, 1, 15, 23, 26, 5, 18, 31, 10,
                        2, 8, 24, 14, 32, 27, 3, 9, 19, 13, 30, 6, 22, 11, 4, 25]
        #Conjunto de cajas S
        self.S_BOX = [
    # S1
    [[14, 4, 13, 1, 2, 15, 11, 8, 3, 10, 6, 12, 5, 9, 0, 7],
     [0, 15, 7, 4, 14, 2, 13, 1, 10, 6, 12, 11, 9, 5, 3, 8],
     [4, 1, 14, 8, 13, 6, 2, 11, 15, 12, 9, 7, 3, 10, 5, 0],
     [15, 12, 8, 2, 4, 9, 1, 7, 5, 11, 3, 14, 10, 0, 6, 13]],
    # S2
    [[15, 1, 8, 14, 6, 11, 3, 4, 9, 7, 2, 13, 12, 0, 5, 10],
     [3, 13, 4, 7, 15, 2, 8, 14, 12, 0, 1, 10, 6, 9, 11, 5],
     [0, 14, 7, 11, 10, 4, 13, 1, 5, 8, 12, 6, 9, 3, 2, 15],
     [13, 8, 10, 1, 3, 15, 4, 2, 11, 6, 7, 12, 0, 5, 14, 9]],
    # S3
    [[10, 0, 9, 14, 6, 3, 15, 5, 1, 13, 12, 7, 11, 4, 2, 8],
     [13, 7, 0, 9, 3, 4, 6, 10, 2, 8, 5, 14, 12, 11, 15, 1],
     [13, 6, 4, 9, 8, 15, 3, 0, 11, 1, 2, 12, 5, 10, 14, 7],
     [1, 10, 13, 0, 6, 9, 8, 7, 4, 15, 14, 3, 11, 5, 2, 12]],
    # S4
    [[7, 13, 14, 3, 0, 6, 9, 10, 1, 2, 8, 5, 11, 12, 4, 15],
     [13, 8, 11, 5, 6, 15, 0, 3, 4, 7, 2, 12, 1, 10, 14, 9],
     [10, 6, 9, 0, 12, 11, 7, 13, 15, 1, 3, 14, 5, 2, 8, 4],
     [3, 15, 0, 6, 10, 1, 13, 8, 9, 4, 5, 11, 12, 7, 2, 14]],
    # S5
    [[2, 12, 4, 1, 7, 10, 11, 6, 8, 5, 3, 15, 13, 0, 14, 9],
     [14, 11, 2, 12, 4, 7, 13, 1, 5, 0, 15, 10, 3, 9, 8, 6],
     [4, 2, 1, 11, 10, 13, 7, 8, 15, 9, 12, 5, 6, 3, 0, 14],
     [11, 8, 12, 7, 1, 14, 2, 13, 6, 15, 0, 9, 10, 4, 5, 3]],
    # S6
    [[12, 1, 10, 15, 9, 2, 6, 8, 0, 13, 3, 4, 14, 7, 5, 11],
     [10, 15, 4, 2, 7, 12, 9, 5, 6, 1, 13, 14, 0, 11, 3, 8],
     [9, 14, 15, 5, 2, 8, 12, 3, 7, 0, 4, 10, 1, 13, 11, 6],
     [4, 3, 2, 12, 9, 5, 15, 10, 11, 14, 1, 7, 6, 0, 8, 13]],
    # S7
    [[4, 11, 2, 14, 15, 0, 8, 13, 3, 12, 9, 7, 5, 10, 6, 1],
     [13, 0, 11, 7, 4, 9, 1, 10, 14, 3, 5, 12, 2, 15, 8, 6],
     [1, 4, 11, 13, 12, 3, 7, 14, 10, 15, 6, 8, 0, 5, 9, 2],
     [6, 11, 13, 8, 1, 4, 10, 7, 9, 5, 0, 15, 14, 2, 3, 12]],
    # S8
    [[13, 2, 8, 4, 6, 15, 11, 1, 10, 9, 3, 14, 5, 0, 12, 7],
     [1, 15, 13, 8, 10, 3, 7, 4, 12, 5, 6, 11, 0, 14, 9, 2],
     [7, 11, 4, 1, 9, 12, 14, 2, 0, 6, 10, 13, 15, 3, 5, 8],
     [2, 1, 14, 7, 4, 10, 8, 13, 15, 12, 9, 0, 3, 5, 6, 11]]
    ]

    def text_to_bits(self, text):
        """Convierte UTF-8 a cadena de bits."""
        return ''.join(format(byte, '08b') for byte in text.encode('utf-8'))

    def bits_to_text(self, bits):
        """Convierte cadena de bits a UTF-8."""
        bytes_list = [int(bits[i:i+8], 2) for i in range(0, len(bits), 8)]
        return bytes(bytes_list).decode('utf-8', errors='replace')

    def print_matrix(self, bits, title, cols=8):
        """Imprime bits en formato matricial con índices para fines didácticos."""
        if not self.verbose: return
        print(f"\n--- {title} ---")
        rows = [bits[i:i+cols] for i in range(0, len(bits), cols)]
        header = " ".join([f"[{j}]" for j in range(cols)])
        print(f"Col:  {header}")
        for idx, row in enumerate(rows):
            formatted_row = "   ".join(list(row))
            print(f"Fila{idx}: {formatted_row}")

    def permute(self, block, table):
        """Aplica una permutación parametrizable."""
        return "".join([block[x - 1] for x in table])

    def xor(self, bin1, bin2):
        return bin(int(bin1, 2) ^ int(bin2, 2))[2:].zfill(len(bin1))

    def apply_sboxes(self, xored_48bits):
        """
        Divide los 48 bits en 8 grupos de 6, consulta las S-Boxes
        y retorna una cadena de 32 bits.
        """
        res_sbox = ""
        if self.verbose: print("\n[Paso a paso: Sustitución S-Boxes]")

        for i in range(8):
            # 1. Extraer bloque de 6 bits para la S-Box i
            block = xored_48bits[i*6 : (i+1)*6]

            # 2. Determinar Fila (Bit 1 y Bit 6)
            row = int(block[0] + block[5], 2)

            # 3. Determinar Columna (Bits 2, 3, 4 y 5)
            col = int(block[1:5], 2)

            # 4. Obtener valor de la tabla y convertir a binario de 4 bits
            val = self.S_BOX[i][row][col]
            val_bin = format(val, '04b')
            res_sbox += val_bin

            if self.verbose:
                print(f"S{i+1}: Bloque {block} -> Fila:{row} Col:{col} -> Valor:{val} ({val_bin})")

        self.print_matrix(res_sbox, "Resultado tras Sustitución (32 bits)", cols=4)

        return res_sbox

    def f_function(self, right_half, subkey, round_num):
        """Función F de la Red de Feistel."""
        if self.verbose: print(f"\n[Función F - Ronda {round_num}]")

        # 1. Expansión
        expanded = self.permute(right_half, self.E)
        self.print_matrix(expanded, f"Expansión E (Ronda {round_num})", 6)

        # 2. XOR con Subclave
        xored = self.xor(expanded, subkey)

        # 3. Sustitución S-Box
        res_sbox = self.apply_sboxes(xored)
        # 4. Permutación final de la función F
        res_perm = self.permute(res_sbox, self.P_TABLE)
        self.print_matrix(res_perm, f"Permutación Final (Ronda {round_num})", 4)

        return res_perm

    def cipher(self, data_64bit, subkeys, decrypt=False):
        """Proceso principal de cifrado/descifrado."""
        if decrypt: subkeys = subkeys[::-1] #Si es descifrado usa las claves al contrario

        # Permutación Inicial
        current_block = self.permute(data_64bit, self.IP)
        self.print_matrix(current_block, "Bloque tras Permutación Inicial (IP)")

        L = current_block[:32]
        R = current_block[32:]

        for i in range(16):
            previous_L = L
            L = R
            f_res = self.f_function(R, subkeys[i], i+1)
            R = self.xor(previous_L, f_res)

            if self.verbose:
                print(f"Fin Ronda {i+1}: L={L}, R={R}")

        # Swap final y Permutación Final
        combined = R + L
        ciphered = self.permute(combined, self.FP)
        self.print_matrix(ciphered, "Resultado Final (Permutación Inversa)")
        return ciphered

"""
Clase para la expansión de claves
"""
class DESKeySchedule:
    def __init__(self, verbose=False):
        self.verbose = verbose
        # Permuted Choice 1 (PC-1): 64 bits -> 56 bits (se descartan los bits de paridad)
        self.PC1 = [57, 49, 41, 33, 25, 17, 9, 1, 58, 50, 42, 34, 26, 18,
                    10, 2, 59, 51, 43, 35, 27, 19, 11, 3, 60, 52, 44, 36,
                    63, 55, 47, 39, 31, 23, 15, 7, 62, 54, 46, 38, 30, 22,
                    14, 6, 61, 53, 45, 37, 29, 21, 13, 5, 28, 20, 12, 4]

        # Permuted Choice 2 (PC-2): 56 bits -> 48 bits
        self.PC2 = [14, 17, 11, 24, 1, 5, 3, 28, 15, 6, 21, 10,
                    23, 19, 12, 4, 26, 8, 16, 7, 27, 20, 13, 2,
                    41, 52, 31, 37, 47, 55, 30, 40, 51, 45, 33, 48,
                    44, 49, 39, 56, 34, 53, 46, 42, 50, 36, 29, 32]

        # Número de desplazamientos a la izquierda por cada ronda (16 rondas)
        self.SHIFTS = [1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1]

    def mostrar_clave_8x8(self, clave_bits):
        """
        Toma una cadena de 64 bits y la muestra en 8 filas de 8 bits
        con encabezados de posición.
        """
        print("ESTRUCTURA DE CLAVE (64 BITS):")
        print("        b1 b2 b3 b4 b5 b6 b7 b8") # b8 suele ser paridad
        for i in range(8):
            byte = clave_bits[i*8 : (i+1)*8]
            bits_espaciados = "  ".join(list(byte))
            print(f"Byte {i+1}: {bits_espaciados}")

    def left_shift(self, bits, n):
        """Desplazamiento circular a la izquierda."""
        return bits[n:] + bits[:n]

    def print_key_matrix(self, bits, title, cols=7):
        """Visualización matricial específica para claves (bloques de 7 bits)."""
        if not self.verbose: return
        print(f"\n--- {title} ---")
        rows = [bits[i:i+cols] for i in range(0, len(bits), cols)]
        for idx, row in enumerate(rows):
            print(f"B{idx+1}: {' '.join(list(row))}")

    def generate_subkeys(self, key_64bit):
        """Algoritmo de generación de las 16 subclaves de 48 bits."""
        if self.verbose:
            print(f"\n[GENERACIÓN DE SUBCLAVES]")
            print(f"Clave Original (64 bits): {key_64bit}")

        # 1. PC-1: Eliminar paridad y permutar
        key_56bit = "".join([key_64bit[x - 1] for x in self.PC1])
        self.print_key_matrix(key_56bit, "Tras PC-1 (56 bits - 8x7)")

        # 2. Dividir en C0 y D0 (28 bits cada uno)
        C = key_56bit[:28]
        D = key_56bit[28:]

        subkeys = []
        for i in range(16):
            # Aplicar desplazamientos según la tabla
            C = self.left_shift(C, self.SHIFTS[i])
            D = self.left_shift(D, self.SHIFTS[i])

            # Combinar y aplicar PC-2 para obtener subclave de 48 bits
            combined = C + D
            subkey = "".join([combined[x - 1] for x in self.PC2])
            subkeys.append(subkey)

            if self.verbose:
                print(f"Ronda {i+1:02d}: Shift {self.SHIFTS[i]} -> Subclave: {subkey[:12]}...{subkey[-12:]}")

        return subkeys
    
    VERIFICAR=False #Activa / Desactiva la verificación en consola de cada paso
print("-----------------Inicio del ejemplo-------------------------------")
des = DESAcademia(verbose=VERIFICAR)
## Texto del mensaje ##
texto = "BBBB"
"""
32 bits + 32 de relleno.
Se usa "B" puesto que en UTF-8 es 42 (0100 0010) y se puede cambiar
por "C" que es 43 (0100 0011) con cambio de 1 solo bit
"""
# el ljust a 64 bits está por si el mensaje es menor de 64 bits
bits_input = des.text_to_bits(texto).ljust(64, '0') #

# Generación de subclaves
hex_valor = '0123456789abcdef' #Clave de prueba de 64 bits
clave = format(int(hex_valor, 16),'064b')

# Algoritmo de expansión de claves
print("INICIANDO GENERACIÓN DE SUBCLAVES...")
ks = DESKeySchedule(verbose=VERIFICAR)
#ks.mostrar_clave_8x8(clave)
subkeys_ejemplo = ks.generate_subkeys(clave)

## Cifrado del mensaje
print("INICIANDO CIFRADO...")
print(f"texto original: {texto}")
des.print_matrix(bits_input,"Texto en bits")

resultado = des.cipher(bits_input, subkeys_ejemplo)
print(f'Resultado final en texto: {des.bits_to_text(resultado)}')
print("\n------------------------------------------------------")

## Inicio del descifrado
print("\nINICIANDO DESCIFRADO...")
#resultado = des.xor(resultado,'1') # Cambiando 1 bit en el resultado
resultado_descifrado = des.cipher(resultado, subkeys_ejemplo, decrypt=True)
print(f'Resultado final en texto: {des.bits_to_text(resultado_descifrado)}')

# Ejemplo de lógica para PKCS7
def pad_pkcs7(data):
    padding_len = 8 - (len(data) % 8)
    return data + (chr(padding_len) * padding_len)

# Ejemplo de lógica para ANSI X9.23
def pad_ansi(data):
    padding_len = 8 - (len(data) % 8)
    return data + ('\0' * (padding_len - 1)) + chr(padding_len)

# --- FUNCIONES DE RELLENO ---
def pad_zeros(data):
    # Rellena con bytes nulos (00) hasta llegar a múltiplo de 8
    padding_len = 8 - (len(data) % 8)
    if padding_len == 8: return data
    return data + ('\0' * padding_len)

def pad_pkcs7(data):
    # Rellena con el valor de la longitud del relleno
    padding_len = 8 - (len(data) % 8)
    # Si es múltiplo exacto, el estándar PKCS7 exige añadir un bloque completo (8 bytes de valor 08)
    if padding_len == 0: padding_len = 8 
    return data + (chr(padding_len) * padding_len)

# --- FUNCIÓN DE CIFRADO POR BLOQUES (ECB y OFB) ---
def cifrar_por_bloques(texto_plano, llave_hex, modo="ECB", relleno="ZEROS"):
    # Instanciamos los motores de DES
    motor_des = DESAcademia(verbose=False)
    motor_ks = DESKeySchedule(verbose=False)
    
    # Preparar Subclaves
    bits_llave = format(int(llave_hex, 16), '064b')
    subclaves = motor_ks.generate_subkeys(bits_llave)
    
    # 1. Aplicar Relleno
    if relleno == "ZEROS":
        texto_preparado = pad_zeros(texto_plano)
    else: # PKCS7
        texto_preparado = pad_pkcs7(texto_plano)
        
    # 2. Segmentar en bloques de 8 caracteres (64 bits)
    bloques = [texto_preparado[i:i+8] for i in range(0, len(texto_preparado), 8)]
    
    resultado_bits = ""
    # Vector de Inicialización (IV) para modo OFB
    iv_bits = motor_des.text_to_bits("ABCDEFGH") 
    
    # 3. Lógica de Modos de Operación
    if modo == "ECB":
        for b in bloques:
            bits_del_bloque = motor_des.text_to_bits(b)
            # ECB cifra cada bloque independientemente
            resultado_bits += motor_des.cipher(bits_del_bloque, subclaves)
            
    elif modo == "OFB":
        temp_iv = iv_bits
        for b in bloques:
            # OFB cifra el IV, luego aplica XOR al texto plano
            temp_iv = motor_des.cipher(temp_iv, subclaves)
            bits_del_bloque = motor_des.text_to_bits(b)
            resultado_bits += motor_des.xor(bits_del_bloque, temp_iv)
            
    return resultado_bits

# --- EJECUCIÓN DE LAS 4 TÉCNICAS REQUERIDAS ---
mensaje_taller = "CRIPTOGRAFIA_CON_DES_PASO_A_PASO" # 32 caracteres
clave_taller = "1122334455667788"

print(f"--- RESULTADOS PUNTO 2.3 ---")
configuraciones = [
    ("ECB", "ZEROS"), ("ECB", "PKCS7"),
    ("OFB", "ZEROS"), ("OFB", "PKCS7")
]

for m, r in configuraciones:
    bits_cifrados = cifrar_por_bloques(mensaje_taller, clave_taller, modo=m, relleno=r)
    # Convertir a Hexadecimal para el informe
    hex_res = format(int(bits_cifrados, 2), 'x')
    print(f"Modo: {m} + Relleno: {r} -> Salida (hex): {hex_res[:32]}...")