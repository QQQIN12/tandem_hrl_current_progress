# Path map

| Historical path | New data-disk path | Status |
|---|---|---|
| /root/gpufree-data/tandem_hrl_620d798 | /root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress | active source moved to the new standard workspace |
| /root/gpufree-data/legacy_zyb_check | /root/gpufree-data/tandem_hrl_workspace/tandem_hrl_current_progress/legacy_zyb_check | present in the main branch |
| standalone reference/checkpoint | /root/gpufree-data/tandem_hrl_workspace/reference/server_snapshot_20260818 or reference_server_data | read-only/deferred reference |

The old absolute project path was not made into a broad symlink. A compatibility link will be considered only if a specific smoke script proves it is required.
