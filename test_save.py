import numpy as np
import h5py
import struct
import datetime

def _write_h5(group, name, data):
    """
    Writes data with the exact attribute encoding MATLAB's C++ engine expects.
    """
    if isinstance(data, dict):
        g = group.require_group(name)
        # MUST be fixed-length bytes for MATLAB's internal parser
        g.attrs.create('MATLAB_class', data=np.bytes_('struct'))
        for k, v in data.items():
            _write_h5(g, k, v)
            
    elif isinstance(data, (str, bytes)):
        s = data if isinstance(data, str) else data.decode('utf-8')
        # MATLAB requires UTF-16LE for 'char' class
        encoded = np.frombuffer(s.encode('utf-16le'), dtype=np.uint16)
        ds = group.create_dataset(name, data=encoded)
        ds.attrs.create('MATLAB_class', data=np.bytes_('char'))
        ds.attrs.create('MATLAB_int_decode', data=np.int32(2))
        
    else:
        d = np.asarray(data)
        if d.size == 0:
            d = np.array([[]], dtype=np.float64)
        
        # Transpose for Column-Major (MATLAB)
        if d.ndim > 1:
            d = d.T
        elif d.ndim == 1:
            d = d.reshape(1, -1) # Force to Row Vector
            
        if d.dtype == bool:
            d = d.astype(np.uint8)
            m_class = 'logical'
        else:
            d = d.astype(np.float64)
            m_class = 'double'
            
        ds = group.create_dataset(name, data=d)
        ds.attrs.create('MATLAB_class', data=np.bytes_(m_class))
        # Important: Mark as non-sparse
        ds.attrs.create('MATLAB_sparse', data=np.uint8(0))

def save_mat_v73(output_file, data_dict):
    # 1. Create HDF5 with 512-byte userblock
    with h5py.File(output_file, 'w', userblock_size=512) as f:
        # ROOT attributes - strictly typed
        f.attrs.create('MATLAB_class', data=np.bytes_('struct'))
        f.attrs.create('MATLAB_major_version', data=np.uint8(7))
        f.attrs.create('MATLAB_minor_version', data=np.uint8(3))
        
        # Create required reference group
        if '#refs#' not in f:
            f.create_group('#refs#')
        
        for k, v in data_dict.items():
            _write_h5(f, k, v)

    # 2. Apply the Binary Signature
    header = bytearray(512)
    date_str = datetime.datetime.now().strftime("%a %b %d %H:%M:%S %Y")
    # Exact text format MATLAB looks for
    description = f"MATLAB 7.3 MAT-file, Platform: PCWIN64, Created on: {date_str} HDF5 schema 1.00 ."
    desc_bytes = description.encode('ascii')
    
    # Pad first 124 bytes with spaces
    header[0:min(len(desc_bytes), 124)] = desc_bytes[:124]
    for i in range(len(desc_bytes), 124):
        header[i] = 32 # ASCII space
    
    # Magic numbers: 0x0200 at 124, 'IM' at 126
    struct.pack_into('<H2s', header, 124, 0x0200, b'IM')

    with open(output_file, 'r+b') as f_bin:
        f_bin.seek(0)
        f_bin.write(header)

if __name__ == "__main__":
    test_payload = {
        'h': 128.0,
        'w': 128.0,
        'blobData': {
            'x1': {'trace': np.random.rand(100), 'id': 1.0}
        }
    }
    save_mat_v73("stable_test.mat", test_payload)
    print("File saved. Try 'load stable_test.mat' in MATLAB.")