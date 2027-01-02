"""A live /yolo toggle outlives a failed write of the routing store."""


def test_live_toggle_survives_failed_persistence_after_initial_restore():
    from approval.gate import clear_session, is_session_yolo_enabled
    from approval.yolo import restore_gateway_yolo, toggle_session_yolo
    key = 'gateway-yolo-persistence-failure'
    def unavailable(enabled):
        raise OSError('routing store unavailable')
    try:
        restore_gateway_yolo(key, False)
        toggle_session_yolo(key, True, persist=unavailable)
        restore_gateway_yolo(key, False)
        assert is_session_yolo_enabled(key) is True
        toggle_session_yolo(key, False, persisted=True, persist=unavailable)
        restore_gateway_yolo(key, True)
        assert is_session_yolo_enabled(key) is False
    finally:
        clear_session(key)
