import os
import torch
import tempfile
import shutil

def save_checkpoint(state, is_best, save_dir, filename='checkpoint.pth', best_filename='best.pth'):
    """
    Saves checkpoint to disk. If is_best is True, also saves as best_filename.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    filepath = os.path.join(save_dir, filename)
    tmp_filepath = filepath + ".tmp"
    
    try:
        torch.save(state, tmp_filepath)
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass
        os.rename(tmp_filepath, filepath)
    except Exception as e:
        print(f"Error saving checkpoint: {e}")
        try:
            torch.save(state, filepath)
        except Exception:
            pass
        
    if is_best:
        best_filepath = os.path.join(save_dir, best_filename)
        tmp_best_filepath = best_filepath + ".tmp"
        try:
            torch.save(state, tmp_best_filepath)
            if os.path.exists(best_filepath):
                try:
                    os.remove(best_filepath)
                except Exception:
                    pass
            os.rename(tmp_best_filepath, best_filepath)
        except Exception as e:
            print(f"Error saving best checkpoint: {e}")
            try:
                torch.save(state, best_filepath)
            except Exception:
                pass

def load_checkpoint(filepath, model, optimizer=None):
    """
    Loads model parameters (state_dict) from filepath.
    If optimizer is provided, loads state_dict of optimizer assuming it is present in checkpoint.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")
    
    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'])
    
    if optimizer and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        
    return checkpoint.get('epoch', 0), checkpoint.get('best_acc', 0.0)
