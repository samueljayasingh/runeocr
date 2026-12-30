import numpy as np

__all__ = ["_remove_padding"]


def _remove_padding(
    pages: list[np.ndarray],
    loc_preds: list[dict[str, np.ndarray]],
    preserve_aspect_ratio: bool,
    symmetric_pad: bool,
    assume_straight_pages: bool,
) -> list[dict[str, np.ndarray]]:
    if preserve_aspect_ratio:
        rectified_preds = []
        for page, dict_loc_preds in zip(pages, loc_preds):
            h, w = page.shape[0], page.shape[1]
            rectified_page_preds = {}
            for k, loc_pred in dict_loc_preds.items():
                loc_pred = loc_pred.copy()
                if h > w:
                    if symmetric_pad:
                        if assume_straight_pages:
                            loc_pred[:, [0, 2]] = (loc_pred[:, [0, 2]] - 0.5) * h / w + 0.5
                        else:
                            if loc_pred.shape[1] == 5:
                                loc_pred[:, :-1, 0] = (loc_pred[:, :-1, 0] - 0.5) * h / w + 0.5
                            else:
                                loc_pred[:, :, 0] = (loc_pred[:, :, 0] - 0.5) * h / w + 0.5
                    else:
                        if assume_straight_pages:
                            loc_pred[:, [0, 2]] *= h / w
                        else:
                            if loc_pred.shape[1] == 5:
                                loc_pred[:, :-1, 0] *= h / w
                            else:
                                loc_pred[:, :, 0] *= h / w
                elif w > h:
                    if symmetric_pad:
                        if assume_straight_pages:
                            loc_pred[:, [1, 3]] = (loc_pred[:, [1, 3]] - 0.5) * w / h + 0.5
                        else:
                            if loc_pred.shape[1] == 5:
                                loc_pred[:, :-1, 1] = (loc_pred[:, :-1, 1] - 0.5) * w / h + 0.5
                            else:
                                loc_pred[:, :, 1] = (loc_pred[:, :, 1] - 0.5) * w / h + 0.5
                    else:
                        if assume_straight_pages:
                            loc_pred[:, [1, 3]] *= w / h
                        else:
                            if loc_pred.shape[1] == 5:
                                loc_pred[:, :-1, 1] *= w / h
                            else:
                                loc_pred[:, :, 1] *= w / h
                rectified_page_preds[k] = np.clip(loc_pred, 0, 1, out=loc_pred)
            rectified_preds.append(rectified_page_preds)
        return rectified_preds
    return loc_preds
