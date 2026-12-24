#!/bin/sh
# Docker on Linux creates missing bind-mount folders as root, and the app must not run as root.
# reports/ comes with the repository, so its owner is the person who cloned it: the app runs
# under the same uid, and the files it writes belong to that person.
set -e
owner=$(stat -c %u:%g reports)
case $owner in 0:*) owner=1000:1000 ;; esac  # cloned as root: use the "app" user
chown "$owner" inbox var reports
exec setpriv --reuid="${owner%:*}" --regid="${owner#*:}" --clear-groups docflow "$@"
